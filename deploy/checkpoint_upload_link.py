"""Create a temporary upload link for a shared MLIP checkpoint file."""

import argparse
import re
from urllib.parse import quote

import boto3
from botocore.config import Config

ENDPOINT = "https://d397c97e690b326793c9671f315a1ba8.r2.cloudflarestorage.com"
PUBLIC_URL = "https://pub-4f36a9f79f334f84ac8fc2f124585ca5.r2.dev"
BUCKET = "mlip-checkpoints"
PREFIX = "babble"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name", help="Unique name for the checkpoint run")
    parser.add_argument("filename", help="Filename to receive, such as best.pt")
    parser.add_argument("--profile", default="mlip-r2")
    parser.add_argument(
        "--expires", type=int, default=86400, help="Link lifetime in seconds"
    )
    args = parser.parse_args()

    for name in (args.run_name, args.filename):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            parser.error(
                "run name and filename must use letters, digits, dots, underscores, or hyphens"
            )
    if not 1 <= args.expires <= 604800:
        parser.error("--expires must be between 1 and 604800 seconds")

    key = f"{PREFIX}/{args.run_name}/{args.filename}"
    session = boto3.Session(profile_name=args.profile)
    client = session.client(
        "s3",
        region_name="auto",
        endpoint_url=ENDPOINT,
        config=Config(signature_version="s3v4"),
    )
    upload_url = client.generate_presigned_url(
        "put_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=args.expires,
    )
    print(f"Upload URL: {upload_url}")
    print(f"Download URL: {PUBLIC_URL}/{quote(key, safe='/')}")


if __name__ == "__main__":
    main()
