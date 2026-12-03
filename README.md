# Video Sorter

Video Sorter is a small desktop program that finds videos by what they show, then moves the matches into a folder you choose.

You type a description such as `cooking`, `soccer`, or `cats playing`. The program looks at frames from each video with a vision model running on your computer, lists the ones that match, and asks where those files should go.

Your videos stay on this computer. They are not uploaded.

## What you need

- Python 3.10 or newer
- ffmpeg and ffprobe on your `PATH`
- Tk (included with the official Python installers on Windows and macOS; on Ubuntu install `python3-tk`)

The first search downloads the vision model, about 350 MB, and saves it for next time.

## Install

On Linux or macOS:

```bash
chmod +x setup.sh
./setup.sh
```

On Windows, from the project folder:

```bat
py -3 -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt --upgrade-strategy only-if-needed
```

Install ffmpeg separately and make sure `ffmpeg` works in a terminal. On Ubuntu: `sudo apt install ffmpeg python3-tk`.

## Start

```bash
.venv/bin/python -m video_sorter
```

On Windows: `.venv\Scripts\python -m video_sorter`

## How to use it

1. Choose the folder that contains your videos. Turn on **Include subfolders** if they are nested.
2. Type what you want to find. Pick **The video is mostly about this**, or **This shows up at least once** if a short appearance is enough.
3. Click **Find matching videos**. The **Match %** column shows how close each video is. Close matches are checked for you. Click a box in the **Move** column, or press Space, to change a row. Selecting a row plays a silent preview of every 5th frame.
4. To watch a video normally, click the preview, double-click its row, or press Enter. Then click **Move checked videos…** and choose the destination folder. Moved videos leave the list, so you can check the next group and move those to a different folder. **Undo last move** puts the last batch back.

The **Vision model** list starts on CLIP ViT-B/32. Pick another listed model, or choose **Custom…** and type any of these:

- An OpenCLIP model and its weights tag, such as `ViT-L-14` and `openai`
- A Hugging Face model, such as `hf-hub:owner/name`
- A local model folder, using **Browse…** next to Model, or a weight file using **Browse…** next to Weights
- A GGUF vision model: the model `.gguf` file and the vision file whose name contains `mmproj`. Choose the folder that holds both, or pick each file with **Browse…**

A GGUF model stays on this computer. It looks at each frame and answers with its own rating from 0 to 100, so a search is slower than with the listed CLIP models.

The first time you use a model, it is downloaded and kept on this computer. Saved frames belong to the model that read them, so switching models reads the videos again. The percentage scale is tuned for the default CLIP model. Another model still ranks the videos, but the numbers can sit higher or lower.

Searching the same folder again is much faster, because frames are remembered under your cache directory. **Tools → Clear saved frame data** forgets them.

## What it can tell

The model compares pictures with your description. It does well with things you can see: cooking, sports, animals, weddings, beaches, cars. It does not listen to speech or music, and it can miss a subject that only flashes by unless you choose the “at least once” option.

The **Match %** column runs from 0% to 100%. A higher percent means the frames look more like your description.

- Videos at 40% or more, and close to the best result, are checked.
- Lower percentages stay unchecked so you can look without moving them.
- If the best video is under 40%, nothing is checked.

The preview has no sound. It shows every 5th frame so a long video does not have to be loaded all at once. Open the file when you want to hear it or watch every frame.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t . -v
```

To also run the check that uses the real vision model:

```bash
RUN_CLIP_TESTS=1 .venv/bin/python -m unittest tests.test_clip_match -v
```
