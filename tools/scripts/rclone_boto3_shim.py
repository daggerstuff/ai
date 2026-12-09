import logging
import subprocess

from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)


MIN_PATH_PARTS = 2


class RcloneS3Paginator:
    def __init__(self, remote):
        self.remote = remote

    def paginate(self, **kwargs):
        bucket = kwargs["Bucket"]
        prefix = kwargs.get("Prefix", "")
        cmd = ["rclone", "lsf", f"{self.remote}:{bucket}/{prefix}", "-R", "--format", "ps", "--files-only"]
        logger.info(f"Rclone list: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        contents = []
        for line in result.stdout.strip().split("\n"):
            if not line:
                continue
            parts = line.split(";")
            if len(parts) >= MIN_PATH_PARTS:
                path = parts[0]
                size = int(parts[1])
                contents.append({"Key": prefix + path, "Size": size, "LastModified": ""})
        yield {"Contents": contents}


class RcloneBody:
    def __init__(self, cmd):
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)

    def iter_lines(self):
        assert self.proc.stdout is not None
        yield from self.proc.stdout

    def read(self):
        assert self.proc.stdout is not None
        return self.proc.stdout.read()


class RcloneS3Client:
    """A drop-in replacement for boto3.client('s3') that uses rclone subprocesses."""

    def __init__(self, remote="HetznerS3"):
        self.remote = remote

    def get_paginator(self, action):
        if action in ("list_objects_v2", "list_object_versions", "list_multipart_uploads"):
            return RcloneS3Paginator(self.remote)
        raise NotImplementedError(f"Paginator for {action} not implemented in rclone shim")

    def head_bucket(self, **kwargs):
        bucket = kwargs["Bucket"]
        # Just check if bucket exists by listing root
        cmd = ["rclone", "lsd", f"{self.remote}:"]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if bucket not in result.stdout:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket")

    def create_bucket(self, **kwargs):
        bucket = kwargs["Bucket"]
        cmd = ["rclone", "mkdir", f"{self.remote}:{bucket}"]
        subprocess.run(cmd, check=True)

    def get_object(self, **kwargs):
        cmd = ["rclone", "cat", f"{self.remote}:{kwargs['Bucket']}/{kwargs['Key']}"]
        # Range is ignored: rclone cat doesn't support byte offsets out-of-the-box
        return {"Body": RcloneBody(cmd)}

    def put_object(self, **kwargs):
        bucket = kwargs["Bucket"]
        key = kwargs["Key"]
        body = kwargs["Body"]
        cmd = ["rclone", "rcat", f"{self.remote}:{bucket}/{key}"]

        if isinstance(body, str):
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
            assert proc.stdin is not None
            proc.stdin.write(body)
            proc.stdin.close()
        elif hasattr(body, "__iter__") and not isinstance(body, (bytes, bytearray)):
            # Handle string iterators (generators)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
            assert proc.stdin is not None
            for chunk in body:
                proc.stdin.write(chunk)
            proc.stdin.close()
        else:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            proc.stdin.write(body)
            proc.stdin.close()

        proc.wait()

    def upload_file(self, **kwargs):
        cmd = ["rclone", "copyto", kwargs["Filename"], f"{self.remote}:{kwargs['Bucket']}/{kwargs['Key']}"]
        subprocess.run(cmd, check=True)

    def download_file(self, **kwargs):
        cmd = ["rclone", "copyto", f"{self.remote}:{kwargs['Bucket']}/{kwargs['Key']}", kwargs["Filename"]]
        subprocess.run(cmd, check=True)


def get_client(*args, **kwargs):
    del args
    del kwargs
    return RcloneS3Client(remote="HetznerS3")
