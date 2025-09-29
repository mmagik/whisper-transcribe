import os
import tempfile
import boto3
import whisper
import runpod
import json

# Load the Whisper model
model = whisper.load_model("base")

def download_from_s3(s3_uri):
    """Downloads a file from S3 to a temporary local file."""
    bucket_name, key = s3_uri.replace("s3://", "").split("/", 1)
    s3 = boto3.client('s3')
    
    # Create a temporary file to download to
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        local_path = tmp_file.name
        s3.download_file(bucket_name, key, local_path)
        return local_path

def upload_to_s3(local_path, s3_uri):
    """Uploads a file from a local path to S3."""
    bucket_name, key = s3_uri.replace("s3://", "").split("/", 1)
    s3 = boto3.client('s3')
    s3.upload_file(local_path, bucket_name, key)

def handler(job):
    """
    RunPod handler function.
    """
    job_input = job['input']
    
    input_audio_s3_uri = job_input.get('audio_url')
    output_transcript_s3_uri = job_input.get('output_url')

    if not input_audio_s3_uri or not output_transcript_s3_uri:
        return {"error": "Missing 'audio_url' or 'output_url' in input."}

    local_audio_path = None
    local_transcript_path = None
    
    try:
        # Download the audio file from S3
        local_audio_path = download_from_s3(input_audio_s3_uri)

        # Perform transcription
        result = model.transcribe(local_audio_path, fp16=False)

        # Create a temporary file for the transcript
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix=".json") as tmp_file:
            local_transcript_path = tmp_file.name
            json.dump(result, tmp_file, indent=2)

        # Upload the transcript JSON back to S3
        upload_to_s3(local_transcript_path, output_transcript_s3_uri)
        
        return {
            "transcript_url": output_transcript_s3_uri,
            "segments": result["segments"]
        }
    except Exception as e:
        return {"error": f"An error occurred: {str(e)}"}
    finally:
        # Clean up temporary files
        if local_audio_path and os.path.exists(local_audio_path):
            os.remove(local_audio_path)
        if local_transcript_path and os.path.exists(local_transcript_path):
            os.remove(local_transcript_path)

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
