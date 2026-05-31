#!/usr/bin/env python3
"""
Download a folder from Google Drive.

Option A — public/shared link (easiest):
  python scripts/sync_gdrive.py --url "https://drive.google.com/drive/folders/XXXX" \\
      --output data/raw/gdrive

Option B — single file:
  python scripts/sync_gdrive.py --url "https://drive.google.com/file/d/XXXX/view" \\
      --output data/raw/file.zip

Option C — full folder via Google Drive API (needs credentials.json):
  python scripts/sync_gdrive.py --folder-id FOLDER_ID --output data/raw/gdrive --api
"""

from __future__ import annotations

import argparse
import re
import time
import zipfile
from pathlib import Path

import gdown
from gdown.exceptions import FileURLRetrievalError


def extract_folder_id(url: str) -> str | None:
    patterns = [
        r"/folders/([a-zA-Z0-9_-]+)",
        r"id=([a-zA-Z0-9_-]+)",
        r"/file/d/([a-zA-Z0-9_-]+)",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _unique_local_path(base_dir: Path, rel_path: str, file_id: str) -> Path:
    """Avoid overwriting when Drive has duplicate filenames (common in field recordings)."""
    rel = Path(rel_path)
    stem = rel.stem
    suffix = rel.suffix
    parent = rel.parent
    unique_name = f"{stem}_{file_id[:8]}{suffix}"
    return base_dir / parent / unique_name


def download_public_folder(folder_id: str, output: Path, unique_names: bool = True) -> None:
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    output.mkdir(parents=True, exist_ok=True)

    if not unique_names:
        gdown.download_folder(url, output=str(output), quiet=False, use_cookies=False)
        return

    entries = gdown.download_folder(
        url, output=str(output), quiet=False, use_cookies=False, skip_download=True
    )
    total = len(entries)
    done = 0
    skipped = 0
    failed = 0
    for i, entry in enumerate(entries, start=1):
        dest = _unique_local_path(output, entry.path, entry.id)
        if dest.exists():
            skipped += 1
            print(f"[{i}/{total}] Skip (exists): {dest.name}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                gdown.download(
                    id=entry.id,
                    output=str(dest),
                    quiet=False,
                    use_cookies=False,
                )
                done += 1
                print(f"[{i}/{total}] Downloaded: {dest.name}")
                break
            except FileURLRetrievalError as exc:
                if attempt < 2:
                    wait = 5 * (attempt + 1)
                    print(f"[{i}/{total}] Rate limited, retry in {wait}s...")
                    time.sleep(wait)
                else:
                    failed += 1
                    print(f"[{i}/{total}] FAILED: {dest.name} ({exc})")
        time.sleep(0.5)

    print(f"\nSummary: {done} downloaded, {skipped} skipped, {failed} failed, {total} total")
    if failed:
        print("Re-run the same command to retry failed/missing files.")


def download_public_file(file_id: str, output: Path) -> None:
    url = f"https://drive.google.com/uc?id={file_id}"
    output.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(url, str(output), quiet=False, fuzzy=True)


def sync_via_api(folder_id: str, output: Path, credentials: Path) -> None:
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
    import io
    import pickle

    SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
    token_path = credentials.parent / "token.pickle"

    creds = None
    if token_path.exists():
        with token_path.open("rb") as f:
            creds = pickle.load(f)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(credentials), SCOPES)
            creds = flow.run_local_server(port=0)
        with token_path.open("wb") as f:
            pickle.dump(creds, f)

    service = build("drive", "v3", credentials=creds)
    output.mkdir(parents=True, exist_ok=True)

    def download_folder_recursive(fid: str, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        query = f"'{fid}' in parents and trashed=false"
        page_token = None
        while True:
            resp = (
                service.files()
                .list(q=query, fields="nextPageToken, files(id, name, mimeType)", pageToken=page_token)
                .execute()
            )
            for item in resp.get("files", []):
                name = item["name"]
                if item["mimeType"] == "application/vnd.google-apps.folder":
                    download_folder_recursive(item["id"], dest / name)
                else:
                    path = dest / name
                    if path.exists():
                        print(f"Skip (exists): {path}")
                        continue
                    request = service.files().get_media(fileId=item["id"])
                    fh = io.BytesIO()
                    downloader = MediaIoBaseDownload(fh, request)
                    done = False
                    while not done:
                        _, done = downloader.next_chunk()
                    path.write_bytes(fh.getvalue())
                    print(f"Downloaded: {path}")
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    download_folder_recursive(folder_id, output)


def maybe_unzip(path: Path) -> None:
    if path.suffix.lower() == ".zip" and path.is_file():
        dest = path.with_suffix("")
        dest.mkdir(exist_ok=True)
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(dest)
        print(f"Extracted to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync audio data from Google Drive.")
    parser.add_argument("--url", help="Google Drive folder or file URL")
    parser.add_argument("--folder-id", help="Drive folder ID (alternative to --url)")
    parser.add_argument("--output", type=Path, default=Path("data/raw/gdrive"))
    parser.add_argument("--api", action="store_true", help="Use Drive API (private folders)")
    parser.add_argument(
        "--credentials",
        type=Path,
        default=Path("credentials.json"),
        help="OAuth credentials for --api mode",
    )
    parser.add_argument(
        "--no-unique-names",
        action="store_true",
        help="Use original Drive filenames (may overwrite duplicates)",
    )
    args = parser.parse_args()

    folder_id = args.folder_id
    if args.url:
        folder_id = extract_folder_id(args.url)

    if not folder_id:
        raise SystemExit("Provide --url or --folder-id")

    output = args.output.resolve()

    if args.api:
        if not args.credentials.exists():
            raise SystemExit(
                f"Missing {args.credentials}. Download OAuth client JSON from Google Cloud Console."
            )
        sync_via_api(folder_id, output, args.credentials)
    elif args.url and "/file/d/" in args.url:
        download_public_file(folder_id, output)
        maybe_unzip(output)
    else:
        download_public_folder(folder_id, output, unique_names=not args.no_unique_names)

    print(f"\nDone. Files saved to: {output}")
    print("Next: python scripts/inventory_audio.py", output)


if __name__ == "__main__":
    main()
