import json
import os
import tempfile
from pathlib import Path

import boto3
from app.workers.ingest_s3_document import ingest_s3_document


def main():

    queue_url = os.environ["JOB_QUEUE_URL"]
    expected_bucket = os.environ["SOURCE_BUCKET"]

    sqs = boto3.client(
        "sqs",
        region_name="ap-south-1"
    )

    s3 = boto3.client(
        "s3",
        region_name="ap-south-1"
    )

    print("Checking SQS for document jobs...")

    response = sqs.receive_message(
        QueueUrl=queue_url,
        MaxNumberOfMessages=1,
        WaitTimeSeconds=10,
        VisibilityTimeout=600
    )

    messages = response.get("Messages", [])

    if not messages:
        print("No messages available.")
        return

    message = messages[0]
    job = json.loads(message["Body"])

    bucket = job["bucket"]
    key = job["key"]

    if bucket != expected_bucket:
        raise ValueError("Unexpected S3 bucket")

    if Path(key).suffix.lower() not in (".txt", ".pdf"):
        print(f"Unsupported document: {key}", flush=True)
        raise ValueError(f"Unsupported document format: {key}")


    print("Message received from SQS")
    print("Bucket:", bucket)
    print("Document:", key)

    with tempfile.TemporaryDirectory() as folder:

        local_path = Path(folder) / Path(key).name

        s3.download_file(
            bucket,
            key,
            str(local_path)
        )

        print("Document downloaded successfully")
        print("File size:", local_path.stat().st_size, "bytes")

        chunk_count = ingest_s3_document(
            local_path=local_path,
            bucket=bucket,
            key=key
        )

        print("Document saved to PostgreSQL")
        print("Chunks stored:", chunk_count)

    # Delete only after PostgreSQL ingestion succeeds
    sqs.delete_message(
        QueueUrl=queue_url,
        ReceiptHandle=message["ReceiptHandle"]
    )

    print("Document ingestion completed successfully.")
    print("SQS message deleted successfully.")


if __name__ == "__main__":
    import time
    import traceback

    print("SupportPilot SQS worker started", flush=True)

    try:
        while True:
            try:
                main()
            except Exception:
                traceback.print_exc()
                print("Worker error. Will continue polling.")
                time.sleep(5)

    except KeyboardInterrupt:
        print("Worker stopped.")