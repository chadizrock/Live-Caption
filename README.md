# Live Caption Translator

Real-time captions with automatic translation for **any audio playing on your device**:
Korean video in VLC, YouTube in Chrome/Edge/Firefox, a game, a call -> captions in English
(or Tagalog, Spanish, Japanese, ...) in a movable bar on top of the screen.

```
engine.py          shared core: audio -> speech recognition (Whisper) -> translation
windows_app.py     Windows app: captures system audio + caption overlay + settings window
server.py          runs the engine for the Android app
android/           Android app (complete Gradle project, Kotlin)
extension/         Microsoft Edge / Chrome extension (captions inside the browser)
installer/         PyInstaller + Inno Setup files that make the Windows installer
.github/workflows/ build.yml - builds the APK and the Windows installer automatically
```

---------------------------------------------------------------------------------------------------

## Get the APK and the Windows installer from GitHub

### 1. Upload the project
Install Git (or GitHub Desktop), create an empty repository on github.com, then in this folder:

```
git init
git add .
git commit -m "Live Caption Translator"
git branch -M main
git remote add origin https://github.com/YOUR-NAME/YOUR-REPO.git
git push -u origin main
```
Use Git or GitHub Desktop rather than the website's "upload files" button: the website often
skips the hidden `.github` folder, and then nothing gets built.

### 2. Let GitHub build it
Open the **Actions** tab of your repo. The workflow *Build APK and Windows installer* starts by
itself after the push (about 5 minutes for Android, 10-15 for Windows). When both jobs are green,
open the run and download from **Artifacts**:

- `LiveCaptionTranslator-apk` -> `LiveCaptionTranslator.apk`
- `LiveCaptionTranslator-windows-installer` -> `LiveCaptionTranslator-Setup-0.0.0-dev.exe`
- `LiveCaptionTranslator-edge-extension` -> `LiveCaptionTranslator-Edge-Extension.zip`

(Artifacts are zipped by GitHub; unzip once. They are kept for 90 days.)

### 3. Make a proper download page (Release)
```
git tag v1.0.0
git push origin v1.0.0
```
This builds again and publishes a **Release** with both files attached, so anyone can download
them from the *Releases* section on your repo page.

### Installing
- **Windows:** run the installer. Windows SmartScreen may say "Windows protected your PC" because the
  installer is not code-signed: click **More info -> Run anyway**. After installing, start
  *Live Caption Translator* from the Start menu. First start downloads the speech model.
- **Android:** copy the APK to the phone, open it, and allow *Install unknown apps* when asked.
  Android 10 or newer. The app also needs `server.py` running on a PC (see below).

### Optional: a stable Android signing key
Without this, every build gets a different temporary key, so a new APK cannot update an older
one (uninstall the old app first). To fix that, create a key once:

```
keytool -genkeypair -v -keystore release.jks -alias livecaption -keyalg RSA -keysize 2048 -validity 10000
```
then in the repo go to *Settings -> Secrets and variables -> Actions* and add:
`ANDROID_KEYSTORE_BASE64` (the file as base64: PowerShell
`[Convert]::ToBase64String([IO.File]::ReadAllBytes("release.jks"))`), `ANDROID_KEYSTORE_PASSWORD`,
`ANDROID_KEY_ALIAS` (`livecaption`), `ANDROID_KEY_PASSWORD`. Keep `release.jks` somewhere safe
and never commit it.

### If a build fails
Open the failed run, click the red step, and copy the last 30 lines of the log. The Windows job
runs a self-test of the built app (it loads the speech model once), so most packaging problems show
up right there.

---------------------------------------------------------------------------------------------------

## Windows app

Installer version: just use the installer above. To run from source instead
(Python 3.10-3.12):

```
pip install -r requirements.txt
python windows_app.py
```

**First start:** the app downloads the speech model once (small is about 460 MB). The caption bar
stays on screen and shows a progress bar with percent and MB. When everything is loaded it shows
"Ready - play a video or audio with speech" and plays a short beep. Later starts skip the download.

A settings window opens: spoken language (or Auto-detect), language to read, translator and
speech model, then **Start captions**. Captions appear after about 1-3 seconds: a live draft
first, then the final sentence after a pause.

**Caption bar:** drag to move; right-click for *Show original text*, *Pause*, *Hide text after
speech ends*, *Larger/Smaller text*, *Quit*. The text disappears by itself shortly after the
speaker stops (1 second by default; change it in the settings window or the right-click menu) and
a new sentence always replaces the old one, so old words never pile up.

**Speed:** *Caption speed* in the settings window chooses *Fastest*, *Balanced* or *Most accurate*.
For the quickest captions use *Fastest* with the `base` or `tiny` model; if captions lag, pick a
smaller model. On Android the server uses `LC_SPEED=fast` by default (`balanced` / `accurate` also work).

| Option | When to use |
|---|---|
| Whisper -> English | Fastest and simplest; fully offline; English captions only. |
| Argos | Fully offline; can read other languages too. Downloads a small language pack (about 100 MB per pair) the first time; until it is ready the app uses Whisper English. |
| Model tiny/base | Slow or old PC. |
| Model small | Good default. |
| Model medium / large-v3-turbo | More accurate, needs a fast PC. |

**Colours:** captions are only white and blue. Every new sentence flips to the other colour, so
separate speech is easy to tell apart (it changes per sentence, not per person).

**If nothing appears after "Ready":** the app listens to the speakers chosen in *Capture audio
from*. Pick the speakers or headphones that really play the video, and right-click the caption bar,
tick **Show audio level**: the meter must move when sound plays. `%APPDATA%\LiveCaptionTranslator\app.log`
also logs one health line every 5 seconds.

**Notes**
- The installer build runs on the CPU. For an NVIDIA GPU, run from source and
  `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`, then pick "NVIDIA GPU (CUDA)".
- Audio is captured from the **default output device**; restart the app after switching
  speakers/headphones.
- Players using *exclusive* fullscreen can hide the caption bar; use borderless/windowed.
- Speech detection adapts to the volume automatically. To force a fixed level: `--threshold 0.02`.
- Settings and a log file live in `%APPDATA%\LiveCaptionTranslator`.

---------------------------------------------------------------------------------------------------

## Android app

The phone captures the audio; a PC (or server) does the recognition and translation.

1. On the PC: `pip install -r requirements-server.txt` then `python server.py`. It prints an
   address such as `192.168.1.20:8765`. Phone and PC on the same Wi-Fi; allow Python through
   Windows Firewall on private networks. Optional environment variables: `LC_MODEL=base`,
   `LC_DEVICE=cuda`, `LC_TRANSLATOR=argos` (default `whisper`), `LC_SPEED=balanced`. There is no password, so keep it on your home network.
2. On the phone: open the app, enter the address, the spoken language (`ko`, `ja`, `auto`, ...)
   and the target (`en`, `tl`, ...), press **Start captions**, and allow *Display over other
   apps*, microphone (Android requires it for audio capture) and the capture prompt.
3. Play a video in any app. Long-press the caption bar or use the notification's Stop button to quit.

Some streaming/DRM apps forbid other apps from recording their audio; those will show no captions.
To build locally instead of on GitHub: open the `android` folder in Android Studio.

---------------------------------------------------------------------------------------------------

## Edge browser extension

Captions for whatever plays in a browser tab (YouTube, any streaming or video site), drawn on top
of the video, also in fullscreen. White/blue text, a new colour for every sentence, and the text
disappears shortly after the speaker stops. No installer, so Windows cannot block it.

### Install (Microsoft Edge)
1. Download `LiveCaptionTranslator-Edge-Extension.zip` from the GitHub *Actions* run (Artifacts) or
   the *Releases* page, and **unzip it** to a folder you will keep (for example `Documents\LiveCaption-Edge`).
2. In Edge open `edge://extensions`, switch **Developer mode** on (left side), click **Load unpacked**
   and choose that folder (the one that contains `manifest.json`).
3. Click the puzzle icon in the toolbar and pin *Live Caption Translator*.

### Use
1. Open the tab with the video and **click the extension icon** (you must do this on each tab).
2. Choose the spoken language and press **Start captions on this tab**.
3. The first time, the speech model downloads (a progress bar shows in the caption bar). After that it
   is cached and starts in seconds. A short "Ready" message appears when it is listening.
4. Press the button again to stop.

### Two engines
- **In this browser** (default): Whisper runs inside Edge, nothing to install. Pick a **Translator**:
  *Google Translate* (default, best quality, any target language; needs internet; only the recognised
  text is sent to Google, never the sound), *Whisper -> English* (offline) or *Original language only*.
  If Google cannot be reached, the caption shows the original text plus a short message saying why.
  Use the `tiny` or `base` model; `small` needs a graphics card. It uses WebGPU when Edge offers it,
  otherwise the slower CPU mode.
- **My PC engine**: start `python server.py` (see the Android section); the extension streams the
  tab's audio to it (Whisper or Argos, fully offline). Best accuracy. Address:
  `localhost:8765` (or the PC's address shown by `server.py`).

### Limits
- Only the sound of the browser tab, and only after you click the icon on that tab.
- Some protected (DRM) sites may deliver silence. Videos that go fullscreen as a bare `<video>` element,
  or inside an iframe, hide the caption bar.
- After you move to a different website in the same tab, click the icon and press Start again.
- If something does not work: `edge://extensions` -> *Live Caption Translator* -> *Details* ->
  *Inspect views* (service worker / offscreen.html) shows the error messages.

Build it yourself: `cd extension && npm install && npm test && node build.mjs` creates the `dist` folder.

---------------------------------------------------------------------------------------------------

## How it works

1. Loopback/playback capture grabs the audio that is being played.
2. A volume gate finds where speech starts and ends; while someone speaks, the last few seconds are
   re-recognised every ~1.2 s (live draft); a pause finalises the sentence.
3. Whisper (faster-whisper) transcribes; the chosen translator converts the text.
4. The caption bar shows the translation, optionally with the original line above it.
