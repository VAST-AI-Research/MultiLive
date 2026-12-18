# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
boto3 = None  # optional
import io
import os
import urllib
import hashlib
import requests
import html
import uuid
import glob
import re
from typing import Any
import multilive.utils.logging_utils as logger


def set_env_vars(credentials_path: str = None) -> None:
    """
    Set the environment variables for FastGen

    Args:
      credentials_path: The path to the JSON file containing AWS credentials and region information.
    """

    # Reads AWS credentials and configuration from a JSON file and sets them as environment variables.
    if credentials_path is not None and os.path.isfile(credentials_path):
        try:
            with open(credentials_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            key_map = {
                "AWS_ACCESS_KEY_ID": "aws_access_key_id",
                "AWS_SECRET_ACCESS_KEY": "aws_secret_access_key",
                "AWS_DEFAULT_REGION": "region_name",
                "AWS_ENDPOINT_URL": "endpoint_url",
                "S3_ENDPOINT_URL": "endpoint_url",
            }
            for env_key, config_key in key_map.items():
                if config_key in config:
                    os.environ[env_key] = config[config_key]
                else:
                    logger.warning(f"Missing key {config_key} in {credentials_path}, skipping env variable {env_key}.")
        except json.JSONDecodeError:
            logger.error(f"Invalid JSON format in {credentials_path}, skip loading AWS credentials.")
        else:
            logger.success(f"AWS credentials loaded from {credentials_path} and set as environment variables.")

    # Set Hugging Face cache directory
    os.environ["HF_HOME"] = os.getenv(
        "HF_HOME", os.path.join(os.getenv("MULTILIVE_OUTPUT_ROOT", "outputs"), ".cache")
    )


def latest_checkpoint(path: str, required_suffixes: tuple[str, ...] | None = None) -> str:
    """Get the latest checkpoint with the largest iteration number from S3 bucket"""

    model_files = []
    available_entries = set()
    if path.startswith("s3://"):
        raise NotImplementedError("S3 checkpoint paths are not enabled in MultiLive; use local paths.")
    elif os.path.exists(path):
        # Get the list of files in the local directory
        available_entries = set(os.listdir(path))
        model_files = [file for file in available_entries if file.endswith(".pth")]

    iterations = []
    for file in model_files:
        file = os.path.basename(file)
        stem = file[:-4] if file.endswith(".pth") else file
        if required_suffixes is not None and not all(f"{stem}.{suffix}" in available_entries for suffix in required_suffixes):
            continue
        try:
            # Assuming file names are like '123.pth'
            iterations.append(int(stem))
        except ValueError:
            pass  # Skip files with invalid names

    if not iterations:
        logger.error(f"No model files found in {path}")
        return ""

    # Find the highest iteration number
    latest_iteration = max(iterations)
    latest_model_path = os.path.join(path, f"{latest_iteration:07d}")

    return latest_model_path


def s3_load(s3_path: str) -> io.BytesIO:
    """Load a file from S3 bucket (not enabled in this release)."""
    raise NotImplementedError(f"S3 paths are not enabled in MultiLive; use local paths (got {s3_path}).")


def s3_save(s3_path: str, data: bytes) -> None:
    """Save a file to S3 bucket (not enabled in this release)."""
    raise NotImplementedError(f"S3 paths are not enabled in MultiLive; use local paths (got {s3_path}).")


def open_url(
    url: str,
    cache_dir: str = None,
    num_attempts: int = 10,
    verbose: bool = True,
    return_filename: bool = False,
    cache: bool = True,
) -> Any:
    """Download the given URL and return a binary-mode file object to access the data."""
    assert num_attempts >= 1
    assert not (return_filename and (not cache))

    # Doesn't look like an URL scheme so interpret it as a local filename.
    if not re.match("^[a-z]+://", url):
        return url if return_filename else open(url, "rb")

    # Handle file URLs.  This code handles unusual file:// patterns that
    # arise on Windows:
    #
    # file:///c:/foo.txt
    #
    # which would translate to a local '/c:/foo.txt' filename that's
    # invalid.  Drop the forward slash for such pathnames.
    #
    # If you touch this code path, you should test it on both Linux and
    # Windows.
    #
    # Some internet resources suggest using urllib.request.url2pathname() but
    # but that converts forward slashes to backslashes and this causes
    # its own set of problems.
    if url.startswith("file://"):
        filename = urllib.parse.urlparse(url).path
        if re.match(r"^/[a-zA-Z]:", filename):
            filename = filename[1:]
        return filename if return_filename else open(filename, "rb")

    # Lookup from cache.
    if cache_dir is None:
        cache_dir = os.path.join(".", ".cache")

    url_md5 = hashlib.md5(url.encode("utf-8")).hexdigest()
    if cache:
        cache_files = glob.glob(os.path.join(cache_dir, url_md5 + "_*"))
        if len(cache_files) == 1:
            filename = cache_files[0]
            return filename if return_filename else open(filename, "rb")

    # Download.
    url_name = None
    url_data = None
    with requests.Session() as session:
        if verbose:
            print("Downloading %s ..." % url, end="", flush=True)
        for attempts_left in reversed(range(num_attempts)):
            try:
                with session.get(url) as res:
                    res.raise_for_status()
                    if len(res.content) == 0:
                        raise IOError("No data received")

                    if len(res.content) < 8192:
                        content_str = res.content.decode("utf-8")
                        if "download_warning" in res.headers.get("Set-Cookie", ""):
                            links = [
                                html.unescape(link) for link in content_str.split('"') if "export=download" in link
                            ]
                            if len(links) == 1:
                                url = requests.compat.urljoin(url, links[0])
                                raise IOError("Google Drive virus checker nag")
                        if "Google Drive - Quota exceeded" in content_str:
                            raise IOError("Google Drive download quota exceeded -- please try again later")

                    match = re.search(r'filename="([^"]*)"', res.headers.get("Content-Disposition", ""))
                    url_name = match[1] if match else url
                    url_data = res.content
                    if verbose:
                        print(" done")
                    break
            except KeyboardInterrupt:
                raise

    # Save to cache.
    if cache:
        safe_name = re.sub(r"[^0-9a-zA-Z-._]", "_", url_name)
        safe_name = safe_name[: min(len(safe_name), 128)]
        cache_file = os.path.join(cache_dir, url_md5 + "_" + safe_name)
        temp_file = os.path.join(cache_dir, "tmp_" + uuid.uuid4().hex + "_" + url_md5 + "_" + safe_name)
        os.makedirs(cache_dir, exist_ok=True)
        with open(temp_file, "wb") as f:
            f.write(url_data)
        os.replace(temp_file, cache_file)  # atomic
        if return_filename:
            return cache_file

    # Return data as file object.
    assert not return_filename
    return io.BytesIO(url_data)
