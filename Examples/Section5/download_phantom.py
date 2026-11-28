import tarfile
from getpass import getpass
from http.client import HTTPException
from os import environ, link
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import HTTPCookieProcessor, build_opener

ARCHIVE = "phantom3d.tar.gz"
PHANTOM_FILES = ("med.npz", "p0.npz")


def archive_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Enter a Zenodo link or an HTTP(S) archive URL.")
    path = parts.path.strip("/").split("/")
    if (parts.hostname == "zenodo.org" and len(path) == 2
            and path[0] in ("record", "records") and path[1].isdigit()):
        query = dict(parse_qsl(parts.query))
        query["download"] = "1"
        return parts._replace(path=f"/records/{path[1]}/files/{ARCHIVE}",
                              query=urlencode(query), fragment="").geturl()
    return url


def download_phantom(url, inputs):
    inputs.mkdir(parents=True, exist_ok=True)
    opener = build_opener(HTTPCookieProcessor())
    file_url = archive_url(url)
    if file_url != url and "token" in dict(parse_qsl(urlsplit(url).query)):
        with opener.open(url, timeout=60):
            pass
    with TemporaryDirectory(dir=inputs) as folder:
        staging = Path(folder)
        with opener.open(file_url, timeout=60) as response:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    name = member.name.removeprefix("./")
                    if name in PHANTOM_FILES:
                        if not member.isfile() or (staging / name).exists():
                            raise tarfile.ReadError("Invalid phantom file in the archive.")
                        with archive.extractfile(member) as source, (staging / name).open("wb") as dest:
                            copyfileobj(source, dest)
        if not all((staging / name).is_file() for name in PHANTOM_FILES):
            raise tarfile.ReadError("Expected med.npz and p0.npz in the phantom archive.")
        for name in PHANTOM_FILES:
            target = inputs / name
            try:
                link(staging / name, target)
            except FileExistsError:
                if not target.is_file():
                    raise


def main():
    inputs = Path(__file__).resolve().parent / "inputs"
    if all((inputs / name).is_file() for name in PHANTOM_FILES):
        print("Phantom inputs are ready.")
        return
    url = environ.get("PAUSCT_PHANTOM_URL", "").strip()
    link_file = inputs / "phantom_url.txt"
    if not url and link_file.is_file():
        url = link_file.read_text(encoding="utf-8").strip()
    if not url:
        url = getpass("Phantom download link: ").strip()
    print("Downloading phantom inputs...", flush=True)
    try:
        download_phantom(url, inputs)
    except HTTPError as error:
        raise SystemExit(f"Phantom download failed (HTTP {error.code}). Check the link's access.") from None
    except (HTTPException, OSError, tarfile.TarError, ValueError):
        raise SystemExit("Could not download or unpack the phantom archive. Check the link and disk space.") from None
    print("Phantom inputs are ready.")


if __name__ == "__main__":
    main()
