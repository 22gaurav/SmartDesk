Free desktop and folder organizer for **macOS** and **Windows**. It groups loose files into well-named folders using a local AI model, tidies your desktop icons, previews every change, and can undo everything. It runs on your computer, with no account and no subscription.

## Which file do I download?

| Your computer | Download |
|---|---|
| Mac with Apple M1/M2/M3/M4 chip | `SmartDeskAI-macOS-AppleSilicon.zip` |
| Mac with Intel chip | `SmartDeskAI-macOS-Intel.zip` (uses the lighter built-in grouping; the MiniLM AI model needs PyTorch, which no longer supports Intel Macs) |
| Windows 10 or 11 (64-bit) | `SmartDeskAI-windows-x64.zip` |

Not sure which Mac you have? Open  → About This Mac. If it says **Chip: Apple M…**, choose Apple Silicon. If it says **Processor: Intel**, choose Intel.

## Mac: install and first launch

1. Double-click the zip to unzip it, then drag **SmartDesk AI** into your **Applications** folder.
2. Open SmartDesk AI. macOS blocks it the first time, because the app isn't signed with a paid Apple developer account. Click **Done**.
3. Open **System Settings → Privacy & Security**. Scroll down to the line about SmartDesk AI and click **Open Anyway**, then confirm with your password or Touch ID. You only need to do this once.
4. Inside the app, click **Allow** when macOS asks for access to your **Desktop**, and **OK** when it asks to control **Finder**. Finder access is needed to move icons, and macOS asks for it when you first apply a layout.

Clicked "Don't Allow" by mistake? Turn it on in **System Settings → Privacy & Security → Files and Folders** (Desktop Folder) and **→ Automation** (Finder).

## Windows: install and first launch

1. Right-click the zip and choose **Extract All…**. Don't run the app from inside the zip.
2. Open the extracted **SmartDesk AI** folder and double-click **SmartDesk AI.exe**. Tip: right-click it and choose **Send to → Desktop (create shortcut)**.
3. If "Windows protected your PC" appears, click **More info → Run anyway**. This appears because the app isn't code-signed.
4. No permission settings are needed. The one exception: if **Windows Security → Virus & threat protection → Ransomware protection → Controlled folder access** is on, choose **Allow an app through Controlled folder access** and add `SmartDesk AI.exe`.

## Good to know

- On Apple Silicon Macs and Windows, the first **Smart Scan** downloads the AI model (about 90 MB). After that, the app works fully offline. **Quick Scan** needs no download.
- Try **Demo mode** in Settings first. It works on a generated sample desktop, so nothing of yours is touched.
- Nothing moves until you click **Apply**, and **History** can undo any change.
