# app.py (SSE + background worker version) - fixed & ready
from flask import Flask, request, jsonify, send_from_directory, abort, url_for, stream_with_context
from flask_cors import CORS
from ultralytics import YOLO
import cv2, os, uuid, json, random, math, threading, time, subprocess
import imageio_ffmpeg
from datetime import datetime, timezone

app = Flask(__name__)
CORS(app)  # allow cross-origin for dev

# Model (put your model file in the same folder)
MODEL_PATH = 'best.pt'   # change if needed
model = YOLO(MODEL_PATH)

BASE_LAT = 12.9716
BASE_LON = 77.5946

# Job store (in-memory). For production use persistent store.
jobs = {}
jobs_lock = threading.Lock()

def random_nearby(lat, lon, meters=50):
    meters = float(meters)
    offset_lat = (random.random() - 0.5) * (meters / 111000.0)
    lon_scale = 111000.0 * max(1e-6, abs(math.cos(math.radians(lat))))
    offset_lon = (random.random() - 0.5) * (meters / lon_scale)
    return lat + offset_lat, lon + offset_lon

def process_job(job_id, input_path):
    """Background video processing; updates jobs[job_id] dict with progress and results."""
    try:
        cap = cv2.VideoCapture(input_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        os.makedirs('outputs', exist_ok=True)
        out_basename = f'annotated_{uuid.uuid4().hex}.mp4'
        out_path = os.path.join('outputs', out_basename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        # store the (initial) basename in the job so events can build a URL if needed
        with jobs_lock:
            jobs[job_id]['status'] = 'processing'
            jobs[job_id]['total_frames'] = total_frames
            jobs[job_id]['output_basename'] = out_basename

        detections = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # Run inference. Use a moderate imgsz for speed.
            results = model.predict(source=frame, imgsz=640, conf=0.25, verbose=False)
            annotated = frame
            if len(results) > 0:
                r = results[0]
                try:
                    annotated = r.plot() if hasattr(r, 'plot') else frame
                except Exception:
                    annotated = frame
                boxes = getattr(r, 'boxes', None)
                if boxes is not None:
                    for box in boxes:
                        try:
                            cls = int(box.cls.cpu().numpy().tolist()[0])
                            conf = float(box.conf.cpu().numpy().tolist()[0])
                            xyxy = box.xyxy.cpu().numpy().tolist()[0]
                        except Exception:
                            cls = int(getattr(box, 'cls', 0))
                            conf = float(getattr(box, 'conf', 0.0))
                            xyxy = [0,0,0,0]
                        lat, lon = random_nearby(BASE_LAT, BASE_LON, meters=100)
                        detections.append({
                            'frame': frame_idx,
                            'class': cls,
                            'confidence': conf,
                            'bbox': xyxy,
                            'timestamp': datetime.now(timezone.utc).isoformat(),
                            'gps': {'lat': lat, 'lon': lon}
                        })

            if annotated is None:
                annotated = frame
            if annotated.dtype != 'uint8':
                annotated = annotated.astype('uint8')
            out.write(annotated)

            # update progress periodically
            if total_frames > 0:
                percent = int((frame_idx / total_frames) * 100)
            else:
                percent = min(99, int(frame_idx % 100))

            with jobs_lock:
                jobs[job_id]['progress'] = percent
                jobs[job_id]['last_frame'] = frame_idx
                # store detections incrementally (careful with memory on large videos)
                jobs[job_id]['detections'] = detections.copy()

        cap.release()
        out.release()

        # --- transcode to H.264 so browsers can play it ---
        # out_path : full path to the mp4 created by OpenCV (e.g. outputs/annotated_xxx.mp4)
        h264_path = out_path.rsplit('.', 1)[0] + '_h264.mp4'
        final_out = out_path  # default fallback to original

        try:
            # run ffmpeg to convert to H.264 video + AAC audio
            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run(
                [
                    ffmpeg_path, '-y', '-i', out_path,
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                    '-c:a', 'aac', '-b:a', '128k',
                    h264_path
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            final_out = h264_path
            # optional: remove original raw file to save disk
            # try: os.remove(out_path)
            # except Exception: pass
            print(f"[ffmpeg] transcoded to {h264_path}")
        except Exception as e:
            print(f"[ffmpeg] transcode failed, using original. error: {e}")

        # save JSON metadata (use basename for meta filename)
        meta_path = final_out.rsplit('.',1)[0] + '.json'
        with open(meta_path, 'w') as f:
            json.dump(detections, f, indent=2)

        # finalize job
        with jobs_lock:
            jobs[job_id]['status'] = 'done'
            jobs[job_id]['progress'] = 100
            jobs[job_id]['output_basename'] = os.path.basename(final_out)
            jobs[job_id]['detections'] = detections

    except Exception as e:
        with jobs_lock:
            jobs[job_id]['status'] = 'error'
            jobs[job_id]['error'] = str(e)
        print(f"[process_job] error for job {job_id}: {e}")

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    file = request.files.get('video')
    if not file:
        return jsonify({'error': 'no file uploaded'}), 400

    os.makedirs('uploads', exist_ok=True)
    input_path = os.path.join('uploads', f'{uuid.uuid4().hex}.mp4')
    file.save(input_path)

    job_id = uuid.uuid4().hex
    with jobs_lock:
        jobs[job_id] = {
            'status': 'queued',
            'progress': 0,
            'detections': [],
            'output_basename': None,
            'error': None,
            'created_at': datetime.now(timezone.utc).isoformat()
        }

    # start background thread
    t = threading.Thread(target=process_job, args=(job_id, input_path), daemon=True)
    t.start()

    # return job id and events endpoint
    events_url = url_for('events', job_id=job_id, _external=True)
    return jsonify({'job_id': job_id, 'events_url': events_url}), 202

@app.route('/events/<job_id>')
def events(job_id):
    # SSE stream generator
    def event_stream():
        last_sent_progress = -1
        while True:
            with jobs_lock:
                job = jobs.get(job_id)
                if job is None:
                    # send error and end
                    yield f"event: error\ndata: {json.dumps({'msg':'job not found'})}\n\n"
                    break
                status = job.get('status', 'queued')
                progress = job.get('progress', 0)
                # small summary to push
                summary = {
                    'job_id': job_id,
                    'status': status,
                    'progress': progress,
                    'last_frame': job.get('last_frame'),
                }

            # send progress update if increased or if done/error
            if progress != last_sent_progress or status in ('done','error'):
                last_sent_progress = progress
                yield f"event: progress\ndata: {json.dumps(summary)}\n\n"

            if status == 'done':
                # build final full URL for video
                with jobs_lock:
                    out_basename = job.get('output_basename')
                # use request context to get host base
                try:
                    base = request.host_url.rstrip('/')
                    video_url = f"{base}/video/{out_basename}"
                    json_url = f"{base}/detections/{out_basename.rsplit('.', 1)[0]}.json"
                except Exception:
                    # fallback to relative
                    video_url = f"/video/{out_basename}"
                    json_url = f"/detections/{out_basename.rsplit('.', 1)[0]}.json"
                final = {'job_id': job_id, 'status': 'done', 'video': video_url, 'detections_url': json_url}
                yield f"event: done\ndata: {json.dumps(final)}\n\n"
                break

            if status == 'error':
                with jobs_lock:
                    err = job.get('error','unknown')
                yield f"event: error\ndata: {json.dumps({'job_id':job_id,'error':err})}\n\n"
                break

            time.sleep(0.5)  # throttle loop
    # stream response with correct mimetype for SSE
    headers = {
      'Cache-Control': 'no-cache',
      'Content-Type': 'text/event-stream',
      'X-Accel-Buffering': 'no'
    }
    return app.response_class(stream_with_context(event_stream()), headers=headers)

@app.route('/video/<path:filename>')
def serve_video(filename):
    outputs_dir = os.path.abspath('outputs')
    safe_name = os.path.basename(filename)
    file_path = os.path.join(outputs_dir, safe_name)
    if not os.path.exists(file_path):
        abort(404)
    return send_from_directory(outputs_dir, safe_name, mimetype='video/mp4')

@app.route('/detections/<path:filename>')
def serve_detections(filename):
    outputs_dir = os.path.abspath('outputs')
    safe_name = os.path.basename(filename)
    if not safe_name.endswith('.json'):
        safe_name += '.json'
    file_path = os.path.join(outputs_dir, safe_name)
    if not os.path.exists(file_path):
        abort(404)
    return send_from_directory(outputs_dir, safe_name, mimetype='application/json')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False, use_reloader=False)
