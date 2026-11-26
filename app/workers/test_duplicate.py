import tempfile
from pathlib import Path

import boto3

from app.workers.ingest_s3_document import ingest_s3_document


bucket = "supportpilot-kb-583372807484"
key = "refund_policy_test.txt"

s3 = boto3.client("s3", region_name="ap-south-1")

with tempfile.TemporaryDirectory() as folder:
    local_path = Path(folder) / key

    s3.download_file(bucket, key, str(local_path))
    print("Document downloaded successfully")

    print("\nFIRST INGESTION")
    first = ingest_s3_document(local_path, bucket, key)
    print("Chunks added:", first)

    print("\nSECOND INGESTION")
    second = ingest_s3_document(local_path, bucket, key)
    print("Chunks added:", second)

    assert second == 0, "Duplicate detection failed"
    print("\nDuplicate protection test PASSED!")