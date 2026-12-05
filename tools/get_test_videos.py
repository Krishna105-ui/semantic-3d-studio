"""Download the free-licence test videos (720p) used to evaluate the engine.

    python tools/get_test_videos.py [folder]        (default: %USERPROFILE%/Downloads/semantic-3d-mapping-videos)
    python tools/get_test_videos.py --check          only check every link answers, download nothing

Why a script and not the files: the Pexels licence (20 Oct 2026) forbids redistributing clips "on a Standalone basis",
so share this list, not the MP4s. Mixkit Free clips may be redistributed. No attribution is required by either,
but credit is kind: the page URL of every clip is below. Motion types were screened (cuts, speed, rotation vs
parallax) on 360p previews on 2026-12-02; "rotation" clips exercise the turn-in-place path like the team's own videos.
"""
import sys
import urllib.request
from pathlib import Path

PX = "https://videos.pexels.com/video-files/{0}/{0}-hd_1280_720_{1}fps.mp4"
MK = "https://assets.mixkit.co/videos/{0}/{0}-720.mp4"
# (file name, download URL, page URL, licence, motion)
CLIPS = [
    ("pexels_house_bar_7578549.mp4", PX.format(7578549, 30), "https://www.pexels.com/video/video-of-a-bar-counter-7578549/", "Pexels", "walkthrough, strong parallax"),
    ("pexels_house_interior_7578547.mp4", PX.format(7578547, 30), "https://www.pexels.com/video/video-of-a-house-interior-7578547/", "Pexels", "walkthrough"),
    ("pexels_house_interior_7578540.mp4", PX.format(7578540, 30), "https://www.pexels.com/video/video-of-a-house-interior-7578540/", "Pexels", "walkthrough"),
    ("pexels_house_7578544.mp4", PX.format(7578544, 30), "https://www.pexels.com/video/7578544/", "Pexels", "walkthrough (same house: multi-video jobs)"),
    ("pexels_house_exterior_7578541.mp4", PX.format(7578541, 30), "https://www.pexels.com/video/an-exterior-design-of-a-modern-house-7578541/", "Pexels", "outdoor, exterior arc"),
    ("pexels_backyard_7578543.mp4", PX.format(7578543, 30), "https://www.pexels.com/video/video-of-a-backyard-7578543/", "Pexels", "outdoor arc"),
    ("pexels_classroom_8500475.mp4", PX.format(8500475, 30), "https://www.pexels.com/video/video-of-a-classroom-8500475/", "Pexels", "walkthrough"),
    ("pexels_classroom_tables_8342695.mp4", PX.format(8342695, 25), "https://www.pexels.com/video/close-up-video-of-tables-and-chairs-inside-the-classroom-8342695/", "Pexels", "slow walk (same classroom as 8342690)"),
    ("pexels_meeting_room_5519767.mp4", PX.format(5519767, 30), "https://www.pexels.com/video/an-empty-meeting-room-5519767/", "Pexels", "arc around a room"),
    ("pexels_living_room_4231455.mp4", PX.format(4231455, 25), "https://www.pexels.com/video/video-footage-of-a-living-room-4231455/", "Pexels", "arc"),
    ("pexels_classroom_pan_8363276.mp4", PX.format(8363276, 30), "https://www.pexels.com/video/an-empty-classroom-8363276/", "Pexels", "rotation (pan)"),
    ("pexels_conference_pan_6951299.mp4", PX.format(6951299, 25), "https://www.pexels.com/video/a-panning-shot-of-a-conference-room-6951299/", "Pexels", "rotation (pan)"),
    ("mixkit_room_terrace_4029.mp4", MK.format(4029), "https://mixkit.co/free-stock-video/interior-of-a-room-with-terrace-4029/", "Mixkit Free", "rotation, 48 s"),
    ("mixkit_hotel_pan_4196.mp4", MK.format(4196), "https://mixkit.co/free-stock-video/luxury-hotel-room-panning-shot-4196/", "Mixkit Free", "rotation (pan)"),
    ("mixkit_small_hotel_room_4197.mp4", MK.format(4197), "https://mixkit.co/free-stock-video/a-look-inside-of-an-small-hotel-room-4197/", "Mixkit Free", "walk + turn in a small room"),
]


def fetch(url, dest=None):
    req = urllib.request.Request(url, headers={"User-Agent": "semantic3d-test-videos/1.0"}, method="GET" if dest else "HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        if dest:
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(r.read())
            tmp.replace(dest)  # no half-written clips left behind if the download breaks
        return r.status


def main():
    check = "--check" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--check"]
    folder = Path(args[0]) if args else Path.home() / "Downloads" / "semantic-3d-mapping-videos"
    folder.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, url, page, licence, motion in CLIPS:
        dest = folder / name
        try:
            if check:
                status = fetch(url)
            elif dest.exists():
                status = "exists"
            else:
                status = fetch(url, dest)
            print(f"{status}  {name}  [{licence}; {motion}]  {page}")
        except OSError as e:
            failed += 1
            print(f"FAILED  {name}: {e}  (page: {page})")
    print(f"{len(CLIPS) - failed}/{len(CLIPS)} ok -> {folder}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
