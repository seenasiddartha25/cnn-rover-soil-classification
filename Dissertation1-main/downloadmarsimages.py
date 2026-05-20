import os
import requests

ROOT_DIR = os.path.join("data", "mars", "raw")
LEFT_DIR = os.path.join(ROOT_DIR, "left")
RIGHT_DIR = os.path.join(ROOT_DIR, "right")

os.makedirs(LEFT_DIR, exist_ok=True)
os.makedirs(RIGHT_DIR, exist_ok=True)

CAMERAS = {
    "MCZ_RIGHT": RIGHT_DIR,
}

NUM_IMAGES_PER_CAMERA = 1000000

BASE_URL = (
    "https://mars.nasa.gov/rss/api/"
    "?feed=raw_images"
    "&category=mars2020,ingenuity"
    "&feedtype=json"
    "&ver=1.2"
    "&order=sol+desc"
    "&condition_2=0:sol:in"
    "&extended=sample_type::thumbnail,sample_type::full,product_type::raw"
)


def fetch_page(search, page=0, num=50):
    url = f"{BASE_URL}&search={search}&page={page}&num={num}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return r.json()


def pick_image_url(image_files):
    if not image_files:
        return None
    if isinstance(image_files, dict):
        return (
            image_files.get("full_res")
            or image_files.get("large")
            or image_files.get("medium")
            or image_files.get("small")
        )
    if isinstance(image_files, list):
        for f in image_files:
            if isinstance(f, dict) and "full" in f.get("sample_type", "").lower():
                return f.get("image") or f.get("file_url")
        for f in image_files:
            if isinstance(f, dict):
                url = f.get("image") or f.get("file_url")
                if url:
                    return url
    return None


def download_for_camera(camera, out_dir, target_count):
    downloaded = 0
    page = 0
    while downloaded < target_count:
        data = fetch_page(search=camera, page=page, num=50)
        items = data.get("images", []) or data.get("items", [])
        if not items:
            break
        for item in items:
            image_files = item.get("image_files") or item.get("imageFiles") or {}
            img_url = pick_image_url(image_files)
            if not img_url:
                continue
            filename = os.path.basename(img_url.split("?")[0])
            save_path = os.path.join(out_dir, filename)
            if os.path.exists(save_path):
                continue
            try:
                resp = requests.get(img_url, timeout=60)
                resp.raise_for_status()
                with open(save_path, "wb") as f:
                    f.write(resp.content)
                downloaded += 1
                if downloaded >= target_count:
                    break
            except Exception:
                pass
        page += 1


def main():
    for cam, out_dir in CAMERAS.items():
        download_for_camera(cam, out_dir, NUM_IMAGES_PER_CAMERA)


if __name__ == "__main__":
    main()
