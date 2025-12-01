from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import whisper
from datetime import timedelta
from fractions import Fraction

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy import signal
from googletrans import Translator

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
# Set to False if you want to keep videos for the /api/video endpoint
DELETE_VIDEO_AFTER_PROCESSING = True

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load Whisper model (base model for faster processing, can be upgraded to large-v2 for better accuracy)
model = whisper.load_model("base")
translator = Translator()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_audio_to_array(video_path):
    """
    Extract audio from video file without using ffmpeg binary.
    Returns audio as numpy array and sample rate.
    Uses PyAV (av) library which is a Python binding to FFmpeg libraries
    but doesn't require the ffmpeg command-line tool.
    """
    try:
        import av
        
        # Open video file with PyAV
        container = av.open(video_path)
        
        # Find audio stream
        audio_stream = None
        for stream in container.streams.audio:
            audio_stream = stream
            break
        
        if audio_stream is None:
            raise RuntimeError("No audio stream found in video file")
        
        # Extract audio frames
        audio_frames = []
        sample_rate = audio_stream.rate
        
        for frame in container.decode(audio_stream):
            # Convert frame to numpy array
            array = frame.to_ndarray()
            # Handle multi-channel audio (convert to mono if needed)
            if len(array.shape) > 1:
                array = np.mean(array, axis=0)
            audio_frames.append(array)
        
        container.close()
        
        # Concatenate all audio frames
        if audio_frames:
            audio_data = np.concatenate(audio_frames)
            # Normalize to float32 range [-1.0, 1.0]
            if audio_data.dtype != np.float32:
                if audio_data.dtype == np.int16:
                    audio_data = audio_data.astype(np.float32) / 32768.0
                elif audio_data.dtype == np.int32:
                    audio_data = audio_data.astype(np.float32) / 2147483648.0
                else:
                    audio_data = audio_data.astype(np.float32)
            
            return audio_data, sample_rate
        else:
            raise RuntimeError("No audio frames extracted from video")
            
    except ImportError:
        raise RuntimeError(
            "PyAV (av) library is required for audio extraction without ffmpeg. "
            "Please install it with: pip install av"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to extract audio: {str(e)}")

def load_audio_no_ffmpeg(audio_path_or_array, sample_rate=None):
    """
    Load audio file without using ffmpeg.
    If audio_path_or_array is a string, load from file using soundfile.
    If it's a numpy array, use it directly and resample if needed.
    Returns audio array at 16000 Hz (Whisper's required sample rate).
    """
    WHISPER_SAMPLE_RATE = 16000
    
    if isinstance(audio_path_or_array, str):
        # Load from file using soundfile
        audio_data, file_sample_rate = sf.read(audio_path_or_array)
    else:
        # It's already a numpy array
        audio_data = audio_path_or_array
        file_sample_rate = sample_rate if sample_rate else 44100
    
    # Ensure mono
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=0)
    
    # Ensure float32
    if audio_data.dtype != np.float32:
        audio_data = audio_data.astype(np.float32)
    
    # Resample to 16000 Hz if needed
    if file_sample_rate != WHISPER_SAMPLE_RATE:
        num_samples = int(len(audio_data) * WHISPER_SAMPLE_RATE / file_sample_rate)
        audio_data = signal.resample(audio_data, num_samples)
    
    return audio_data

def format_timestamp(seconds):
    """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = int((td.total_seconds() - total_seconds) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"

def generate_srt(transcription_result, output_path):
    """Generate SRT subtitle file from Whisper transcription"""
    segments = transcription_result.get("segments", [])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for i, segment in enumerate(segments, 1):
            start_time = format_timestamp(segment['start'])
            end_time = format_timestamp(segment['end'])
            text = segment['text'].strip()
            
            f.write(f"{i}\n")
            f.write(f"{start_time} --> {end_time}\n")
            f.write(f"{text}\n\n")
    
    return output_path

def generate_vtt(transcription_result, output_path):
    """Generate VTT subtitle file from Whisper transcription"""
    segments = transcription_result.get("segments", [])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("WEBVTT\n\n")
        
        for segment in segments:
            start_time = format_timestamp(segment['start']).replace(',', '.')
            end_time = format_timestamp(segment['end']).replace(',', '.')
            text = segment['text'].strip()
            
            f.write(f"{start_time} --> {end_time}\n")
            f.write(f"{text}\n\n")
    
    return output_path


def translate_segments(segments, target_language):
    """Translate each subtitle segment text into the target language."""
    translated_segments = []
    for segment in segments:
        text = segment.get("text", "").strip()
        if not text:
            translated_segments.append(segment)
            continue
        try:
            translated_text = translator.translate(text, dest=target_language).text
        except Exception as translate_error:
            print(f"Translation error for text '{text}': {translate_error}")
            translated_text = text  # fall back to original text
        new_segment = dict(segment)
        new_segment["text"] = translated_text
        translated_segments.append(new_segment)
    return translated_segments


def load_font_for_language(font_size):
    """Load a font that supports multilingual characters."""
    font_candidates = [
        "C:/Windows/Fonts/malgun.ttf",          # Korean
        "C:/Windows/Fonts/msyh.ttc",            # Simplified Chinese
        "C:/Windows/Fonts/msgothic.ttc",        # Japanese
        "C:/Windows/Fonts/arialuni.ttf",        # Arial Unicode
        "arial.ttf"
    ]
    for font_path in font_candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, font_size)
            except Exception:
                continue
    return ImageFont.load_default()

def burn_subtitles_into_video(video_path, transcription_result, output_video_path):
    """
    Burn subtitles into video using PyAV and PIL.
    Creates a new video file with hardcoded subtitles.
    """
    import av

    input_container = None
    output_container = None

    try:
        # Verify input video exists
        if not os.path.exists(video_path):
            raise RuntimeError(f"Input video file not found: {video_path}")
        
        print(f"Opening input video: {video_path}")
        # Open input video
        input_container = av.open(video_path)
        video_stream = input_container.streams.video[0]
        audio_stream = input_container.streams.audio[0] if len(input_container.streams.audio) > 0 else None
        
        # Get video properties
        # PyAV needs a Fraction for frame rate, not a float
        if video_stream.average_rate:
            fps_float = float(video_stream.average_rate)
            fps = Fraction(int(fps_float * 100), 100).limit_denominator(1000)
        else:
            fps = Fraction(30, 1)  # Default to 30 fps
        
        width = video_stream.width
        height = video_stream.height
        
        print(f"Video properties: {width}x{height} @ {float(fps)} fps (Fraction: {fps})")
        
        # Create output container
        print(f"Creating output video: {output_video_path}")
        output_container = av.open(output_video_path, mode='w')
        
        # Use libx264 codec for output (widely compatible)
        output_video_stream = output_container.add_stream('libx264', rate=fps)
        output_video_stream.width = width
        output_video_stream.height = height
        output_video_stream.pix_fmt = 'yuv420p'
        output_video_stream.options = {'crf': '23', 'preset': 'medium'}
        
        # Prepare for audio stream copy (no re-encoding)
        output_audio_stream = None
        audio_copy_container = None
        audio_input_stream = None
        if audio_stream:
            print(f"Audio stream found: {audio_stream.rate} Hz, {audio_stream.channels} channels")
            audio_copy_container = av.open(video_path)
            audio_input_streams = [s for s in audio_copy_container.streams if s.type == 'audio']
            if audio_input_streams:
                audio_input_stream = audio_input_streams[0]
                output_audio_stream = output_container.add_stream(audio_input_stream.codec.name, rate=audio_input_stream.rate)
                print(f"Copying audio codec: {audio_input_stream.codec.name}")
            else:
                print("Warning: No audio stream found when preparing copy.")
        else:
            print("No audio stream found in input video")
        
        # Prepare subtitle segments with timing
        segments = transcription_result.get("segments", [])
        subtitle_timings = [(seg['start'], seg['end'], seg['text'].strip()) for seg in segments]
        
        font_size = max(24, int(height * 0.04))
        font = load_font_for_language(font_size)
        
        print(f"Processing video frames and burning subtitles...")
        frame_count = 0
        
        # Process video frames
        print("Starting frame processing...")
        for frame in input_container.decode(video_stream):
            try:
                # Get current time in seconds
                current_time = float(frame.time) if frame.time is not None else 0.0
                
                # Find subtitle text for current time
                subtitle_text = None
                for start_time, end_time, text in subtitle_timings:
                    if start_time <= current_time < end_time:
                        subtitle_text = text
                        break
                
                # Convert frame to PIL Image
                img = frame.to_image()
                
                # Draw subtitle if present
                if subtitle_text:
                    draw = ImageDraw.Draw(img)
                    
                    # Calculate text position (bottom center with padding)
                    text_bbox = draw.textbbox((0, 0), subtitle_text, font=font)
                    text_width = text_bbox[2] - text_bbox[0]
                    text_height = text_bbox[3] - text_bbox[1]
                    
                    # Position at bottom center
                    x = (width - text_width) // 2
                    y = height - text_height - int(height * 0.1)  # 10% from bottom
                    
                    # Draw text with outline (shadow) for better visibility
                    # Draw outline (black)
                    for adj in range(-2, 3):
                        for adj2 in range(-2, 3):
                            if adj != 0 or adj2 != 0:
                                draw.text((x + adj, y + adj2), subtitle_text, font=font, fill='black')
                    
                    # Draw main text (white)
                    draw.text((x, y), subtitle_text, font=font, fill='white')
                
                # Convert PIL Image back to PyAV frame
                frame_array = np.array(img)
                new_frame = av.VideoFrame.from_ndarray(frame_array, format='rgb24')
                new_frame.pts = frame.pts
                new_frame.time_base = frame.time_base
                
                # Encode and mux frame
                for packet in output_video_stream.encode(new_frame):
                    output_container.mux(packet)
                
                frame_count += 1
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count} frames...")
            except Exception as frame_error:
                print(f"Error processing frame {frame_count}: {frame_error}")
                # Continue with next frame
                continue
        
        # Copy audio packets if available
        if output_audio_stream and audio_copy_container and audio_input_stream:
            print("Copying audio stream packets...")
            audio_packet_count = 0
            for packet in audio_copy_container.demux(audio_input_stream):
                if packet.dts is None:
                    continue
                packet.stream = output_audio_stream
                output_container.mux(packet)
                audio_packet_count += 1
            print(f"Copied {audio_packet_count} audio packets")
        
        # Flush video encoder
        print("Flushing encoders...")
        try:
            for packet in output_video_stream.encode(None):
                output_container.mux(packet)
        except (av.AVError, EOFError) as final_flush_error:
            print(f"Final video encoder flush warning: {final_flush_error}")
        
        # Close containers
        output_container.close()
        output_container = None
        input_container.close()
        input_container = None
        
        # Verify output file was created
        if not os.path.exists(output_video_path):
            raise RuntimeError(f"Output video file was not created: {output_video_path}")
        
        file_size = os.path.getsize(output_video_path)
        print(f"Video with subtitles created successfully: {output_video_path} ({file_size / 1024 / 1024:.2f} MB)")
        return output_video_path
        
    except ImportError:
        raise RuntimeError("PyAV (av) library is required. Please install it with: pip install av")
    except Exception as e:
        raise RuntimeError(f"Failed to burn subtitles into video: {str(e)}")
    finally:
        # Ensure containers are closed even on failure
        if output_container is not None:
            try:
                output_container.close()
            except Exception:
                pass
        if audio_copy_container is not None:
            try:
                audio_copy_container.close()
            except Exception:
                pass
        if input_container is not None:
            try:
                input_container.close()
            except Exception:
                pass

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

@app.route('/api/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    
    file = request.files['video']
    language = request.form.get('language', 'en')  # Default to English
    
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Allowed: MP4, AVI, MOV, MKV, WEBM"}), 400
    
    try:
        # Save uploaded file
        filename = file.filename
        video_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(video_path)
        
        # Extract audio without using ffmpeg
        # Whisper's transcribe can accept numpy arrays directly, avoiding ffmpeg entirely
        try:
            # Extract audio from video to numpy array
            print(f"Extracting audio from video: {video_path}")
            audio_data, original_sample_rate = extract_audio_to_array(video_path)
            print(f"Audio extracted: {len(audio_data)} samples at {original_sample_rate} Hz")
            
            # Load audio in Whisper's required format (16000 Hz, float32, mono)
            audio_whisper = load_audio_no_ffmpeg(audio_data, original_sample_rate)
            print(f"Audio prepared for Whisper: {len(audio_whisper)} samples at 16000 Hz")
            
            # Also patch whisper.load_audio in case it's called internally
            # This prevents Whisper from calling ffmpeg if it tries to load audio from a file
            original_load_audio = whisper.load_audio
            import whisper.audio as whisper_audio_module
            
            def patched_load_audio(file_path, sr=16000):
                """Patched load_audio that uses soundfile instead of ffmpeg"""
                try:
                    if isinstance(file_path, np.ndarray):
                        return file_path
                    # Use our ffmpeg-free loader
                    return load_audio_no_ffmpeg(file_path, sr)
                except Exception as e:
                    print(f"Error in patched_load_audio: {e}")
                    raise
            
            # Apply the patch to both locations
            whisper.load_audio = patched_load_audio
            whisper_audio_module.load_audio = patched_load_audio
            
            print(f"Starting Whisper transcription...")
            # Transcribe using Whisper with the audio array directly (no file needed!)
            # This completely bypasses ffmpeg
            # Supported languages: en, es, fr, de, it, pt, ja, zh, ko, etc.
            transcription_result = model.transcribe(
                audio_whisper,  # Pass numpy array directly - no file, no ffmpeg!
                language=language if language != 'auto' else None,
                task="transcribe"
            )
            print(f"Transcription completed successfully")
            
            # Restore original load_audio
            whisper.load_audio = original_load_audio
            whisper_audio_module.load_audio = original_load_audio
                    
        except RuntimeError as e:
            # Restore original load_audio on error
            if 'original_load_audio' in locals():
                whisper.load_audio = original_load_audio
                if 'whisper_audio_module' in locals():
                    whisper_audio_module.load_audio = original_load_audio
            # If audio extraction fails, provide helpful error message
            error_msg = str(e)
            print(f"RuntimeError: {error_msg}")
            import traceback
            traceback.print_exc()
            return jsonify({
                "error": error_msg,
                "suggestion": "Please ensure PyAV (av) is installed: pip install av"
            }), 500
        except Exception as e:
            # Restore original load_audio on error
            if 'original_load_audio' in locals():
                whisper.load_audio = original_load_audio
                if 'whisper_audio_module' in locals():
                    whisper_audio_module.load_audio = original_load_audio
            error_msg = str(e)
            print(f"Exception during processing: {error_msg}")
            import traceback
            traceback.print_exc()
            return jsonify({
                "error": f"Processing failed: {error_msg}",
                "type": type(e).__name__,
                "traceback": traceback.format_exc() if 'traceback' in dir() else None
            }), 500
        
        # Handle translation if the user selected a target language
        original_language = transcription_result.get("language")
        target_language = language if language != 'auto' else original_language
        if target_language and original_language and target_language != original_language:
            print(f"Translating subtitles from {original_language} to {target_language}...")
            translated_segments = translate_segments(transcription_result.get("segments", []), target_language)
            transcription_result["segments"] = translated_segments
            transcription_result["text"] = " ".join(segment.get("text", "") for segment in translated_segments)
            transcription_result["language"] = target_language
            print("Translation completed.")
        elif language == 'auto':
            target_language = original_language
        print(f"Final subtitle language: {target_language}")
        
        # Generate subtitle files
        base_name = os.path.splitext(filename)[0]
        srt_path = os.path.join(OUTPUT_FOLDER, f"{base_name}.srt")
        vtt_path = os.path.join(OUTPUT_FOLDER, f"{base_name}.vtt")
        
        generate_srt(transcription_result, srt_path)
        generate_vtt(transcription_result, vtt_path)
        
        # Generate video with burned subtitles
        # IMPORTANT: Do this BEFORE deleting the original video!
        video_with_subs_path = os.path.join(OUTPUT_FOLDER, f"{base_name}_with_subs.mp4")
        video_with_subs_created = False
        
        # Check if we have segments to burn
        segments = transcription_result.get("segments", [])
        if not segments:
            print("WARNING: No subtitle segments found in transcription result. Cannot create video with subtitles.")
        # Verify original video still exists
        elif not os.path.exists(video_path):
            print(f"ERROR: Original video file not found: {video_path}")
            print("Cannot create video with subtitles without original video.")
        else:
            print(f"Burning subtitles into video...")
            print(f"Input video: {video_path} (exists: {os.path.exists(video_path)})")
            print(f"Output video: {video_with_subs_path}")
            print(f"Number of subtitle segments: {len(segments)}")
            try:
                burn_subtitles_into_video(video_path, transcription_result, video_with_subs_path)
                # Verify the file was created
                if os.path.exists(video_with_subs_path):
                    video_with_subs_created = True
                    file_size = os.path.getsize(video_with_subs_path)
                    print(f"✓ Video with subtitles created successfully: {video_with_subs_path} ({file_size / 1024 / 1024:.2f} MB)")
                else:
                    print(f"✗ ERROR: Video file was not created at {video_with_subs_path}")
                    print(f"   Check if the directory exists: {OUTPUT_FOLDER}")
                    print(f"   Directory exists: {os.path.exists(OUTPUT_FOLDER)}")
            except Exception as e:
                print(f"✗ ERROR: Failed to create video with subtitles: {e}")
                import traceback
                traceback.print_exc()
                # Don't fail the entire request, but log the error
        
        # Clean up original video file after processing to save storage
        # Only delete if we successfully created the video with subtitles
        if DELETE_VIDEO_AFTER_PROCESSING and video_with_subs_created and os.path.exists(video_path):
            try:
                print(f"Deleting original video file to save storage: {video_path}")
                os.remove(video_path)
            except Exception as cleanup_error:
                print(f"Warning: Could not delete video file {video_path}: {cleanup_error}")
                # Don't fail the request if cleanup fails
        elif DELETE_VIDEO_AFTER_PROCESSING and not video_with_subs_created:
            print("Skipping deletion of original video because video with subtitles was not created.")
        
        return jsonify({
            "success": True,
            "message": "Video processed successfully",
            "video_id": base_name,
            "transcription": transcription_result.get("text", ""),
            "segments": transcription_result.get("segments", []),
            "language": transcription_result.get("language", language),
            "video_with_subs": video_with_subs_created
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/download/<video_id>/<format>', methods=['GET'])
def download_subtitle(video_id, format):
    """Download subtitle file in SRT or VTT format"""
    if format not in ['srt', 'vtt']:
        return jsonify({"error": "Invalid format. Use 'srt' or 'vtt'"}), 400
    
    file_path = os.path.join(OUTPUT_FOLDER, f"{video_id}.{format}")
    
    if not os.path.exists(file_path):
        return jsonify({"error": "Subtitle file not found"}), 404
    
    return send_file(file_path, as_attachment=True, download_name=f"{video_id}.{format}")

@app.route('/api/video/<video_id>', methods=['GET'])
def get_video(video_id):
    """Get the original video file"""
    # Try to find the video file
    for ext in ALLOWED_EXTENSIONS:
        video_path = os.path.join(UPLOAD_FOLDER, f"{video_id}.{ext}")
        if os.path.exists(video_path):
            return send_file(video_path)
    
    # Video might have been deleted after processing to save storage
    return jsonify({
        "error": "Video file not found",
        "message": "Video may have been deleted after processing to save storage. Set DELETE_VIDEO_AFTER_PROCESSING=False in app.py to keep videos."
    }), 404

@app.route('/api/video-with-subs/<video_id>', methods=['GET'])
def get_video_with_subs(video_id):
    """Get the video file with burned subtitles"""
    video_with_subs_path = os.path.join(OUTPUT_FOLDER, f"{video_id}_with_subs.mp4")
    
    if os.path.exists(video_with_subs_path):
        return send_file(video_with_subs_path, as_attachment=True, download_name=f"{video_id}_with_subs.mp4")
    
    return jsonify({
        "error": "Video with subtitles not found",
        "message": "The video with burned subtitles was not generated or has been deleted."
    }), 404

if __name__ == '__main__':
    print("Starting Cerevyn Video-to-Subtitle API...")
    print("Loading Whisper model (this may take a moment)...")
    app.run(debug=True, port=5000, host='0.0.0.0')