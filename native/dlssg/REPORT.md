# DLSS Frame Generation 用在影片上：可行性探針報告

2026-12-20，RTX 5070 Ti，驅動 610.88，DLSS SDK 310.9.16（`nvngx_dlssg.dll` 310.9.16.0，NVIDIA 簽章有效），
mpv（C:\mpv）內建的 VapourSynth R70。分支 `dlssg-probe`。

## 結論：可以做，建議進入正式整合

- **DLSS-G 能補影片的幀，而且比交叉淡化好得多。** 已知位移的平移測試（1080p、真實幀間距 16 px）：
  生成幀對照被跳過的真實幀 **40.4 dB**，交叉淡化 26.5 dB。
- **在真的 mpv 裡跑通了。** `--vf=vapoursynth` 載入外掛，30 → 60 fps，生成幀對照真正的 60 fps 標準答案
  平均 **44.2 dB**（中位數 42.5 dB）。真實幀經過 RGB 來回轉換是 59.4 dB。
- **1080p 的 2×–4× 都有大量餘裕；4K 的 2× 也能即時，而且比現在的 RIFE 快。** 數字見下表。
- **不需要 TensorRT engine 編譯。** RIFE 第一次播新解析度要先編約 40 秒（§9.62、§9.66），DLSS-G 建立功能只要一瞬間。
  FM 1.6.15–1.6.18 那一串「編譯時暫停」的複雜度，對這個後端來說不存在。

## 量到的數字

### 每對來源幀的成本（獨立測試程式，`dlssg_probe.exe`）

| | 1080p 2× | 1080p 3× | 1080p 4× | 4K 2× |
|---|---|---|---|---|
| 總計（中位數） | 2.45 ms | 3.40 ms | 4.39 ms | 5.60 ms |
| GPU（打包 + DLSS-G + 解包） | 1.14 ms | 1.68 ms | 2.23 ms | 2.52 ms |
| PSNR（DLSS-G / 交叉淡化） | 40.38 / 26.47 dB | 32.50 / 24.56 dB | 32.00 / 23.27 dB | — |

3×、4× 的 PSNR 較低，是因為測試時真實幀間距跟著變成 24 px、32 px，不是同一道題目。

### 在 mpv 裡的實際吞吐量（`--untimed --vo=null`，含解碼與 YUV↔RGB 轉換）

| | 輸出 fps | 即時需要（23.976 來源） | 餘裕 |
|---|---|---|---|
| 1080p 2× | 221.0 | 48.0 | 4.61 倍 |
| 1080p 3× | 282.6 | 71.9 | 3.93 倍 |
| 1080p 4× | 290.7 | 95.9 | 3.03 倍 |
| 4K 2× | 63.1 | 48.0 | 1.32 倍 |
| 4K 3× | 78.9 | 71.9 | 1.10 倍 |
| 4K 4× | 81.4 | 95.9 | **0.85 倍（不即時）** |

對照 HANDOFF §9.62 的 RIFE 4.26（TensorRT level 3，VSPipe 量法不同，只能看數量級）：1080p 2× 200.3 fps，4K 2× 51.5 fps。
4K 剩下的成本大多是 zimg 在 CPU 上做的 YUV↔RGB 轉換（只轉換不插幀 112 fps）。把轉換搬到 GPU 是下一步能拿到的最大一塊。

## 四個不是一開始就知道的發現

1. **DLSS-G 310.9.16 不讀傳入的 motion vector。** 用 NVIDIA 硬體光流（NVOF）算出的向量，在已知平移上驗證是
   中位數 (16.00, 0.00) px，完全正確。但把向量設成 0 倍、1 倍、50 倍或反向，PSNR 都在 40.36–40.43 dB。
   它自己從畫面估運動。所以 **NVOF 整段拿掉**：每對幀省 1.8–2.5 ms，也少了一個依賴。
   開著 NVOF 時，行程在乾淨的清理之後會在驅動 `nvwgf2umx.dll` 內崩潰；拿掉之後 exit 0。（含 NVOF 的版本在 commit `18244e6`。）
2. **NVOF 的 ABGR8 輸入是 DXGI 的 B8G8R8A8。** 給 R8G8B8A8 不會報錯，只會回傳錯的向量（純水平平移讀成 (7.7, -11.8) px）。
   temporal hints 開著時，錯誤還會逐幀累積。Veyra 的 `NvOfSession` 兩件事都寫對了，這裡是對照它找出來的。
   既然 NVOF 已經拿掉，這只對之後想重新啟用它的人有用。
3. **DLSS-G 不偵測硬剪接。** 兩段無關畫面接在一起時，剪接點那一幀對前後兩幀只有 11.5 / 11.0 dB，
   對 50/50 混合也只有 19.8 dB，是一張壞畫面。外掛現在會讀 `misc.SCDetect` 設的 `_SceneChangePrev/Next`
   （FM 的 RIFE 腳本本來就這樣做），遇到剪接就重複前一幀；實測剪接點那一幀和前一幀完全相同，前後幀對齊不變。
4. **CPU 上的逐像素轉換才是瓶頸，不是 DLSS-G。** 第一版在 CPU 上交換色彩通道，4K 一對幀 18.2 ms，其中 15 ms 是搬資料。
   改成 GPU compute shader 打包／解包、CPU 只做逐行 memcpy 之後是 5.6 ms，畫質數字逐位不變。

## 授權：FM 要做什麼

讀的是 SDK 隨附的 `LICENSE.txt`（NVIDIA RTX SDKs License）。不是法律意見。

- **GPL 要加例外。** 條款 2(e)：不得以會讓 SDK 受開源授權約束的方式使用它。FM 正在改成 GPL-3.0-or-later
  （擁有者主工作樹裡、尚未提交）。要在同一個提交裡加上 GPL 第 7 條的附加許可，允許與 NVIDIA 的 SDK 及其未修改的執行檔結合散布，
  且這些部分不必提供原始碼。Veyra 的 NOTICE.md 第 9 行是一個可參考的寫法。
- **署名。** 7.1(b)：用了 DLSS／NGX SDK 的應用程式，要在啟動畫面或「關於」中註明，並放 NVIDIA 商標。
  網站或宣傳上使用 NVIDIA 商標要先送審（7.2(c)）。也不能暗示 NVIDIA 背書（2(c)）。
- **執行檔只能隨應用程式散布**（1(c)、2(b)）。`nvngx_dlssg.dll` 不能單獨散布，也因此不進這個 repo 的版控；
  `fetch_sdks.ps1` 從 NVIDIA 的 GitHub 以固定 commit 下載，並核對 SHA-256 與簽章。FM 的作法可以比照 TensorRT：首次安裝時下載。
- **不准繞過技術限制**（2(d)）。Veyra 為 RTX 30／40 解鎖多幀生成的那套，絕對不能用。

這份原型是我自己寫的，只參考 Veyra 的作法與慣例，沒有複製它的程式碼（Veyra 是 GPL-3.0，FM 的 HEAD 還是 MIT）。

## 沒有量、或量不到的

- **和 RIFE 的畫質並排比較**：擁有者判斷 Veyra 已經證明 DLSS-G 用在影片上可行，這一輪沒做。
- **動畫特有的情況**：一拍二／一拍三的重複幀、大面積平塗、字幕。測試片是合成的平移與剪接。
- **硬體範圍**：只有這張 RTX 5070 Ti（MultiFrameCountMax = 5，最多 6×）。RTX 40 系只有 2×，RTX 30 系與 AMD 不能用，
  FM 要保留 RIFE 當後備。
- mpv 編碼測試的最後兩幀少了（SCDetect 在檔尾需要多看一幀），只影響測試輸出的尾端，播放不受影響。

## 已接進 FM（分支 `dlssg-probe`）

推論後端多一個「DLSS」（`backend = "dlssg"`），只有手動選才會用到。`render_vpy` 產生 DLSSG 腳本（沿用 SCDetect 與色彩處理，
倍數超過 GPU 上限時外掛夾住、輸出幀率回讀）；`diagnose()` 只要外掛、NVIDIA 執行檔與 NVIDIA 顯示卡；`bootstrap` 從
NVIDIA 官方 GitHub 下載並核對 SHA-256，不下載 TensorRT 與 RIFE 模型；面板不再寫 RIFE 模型名；`build.bat` 先建外掛。

**完整 FM（含 watcher）對真 mpv 的端對端**（C:\mpv 設定、聲音輸出音量 0、1080p 23.976 fps、2×、10 次真人節奏的 seek）：

| | 第一版 | 修正後 |
|---|---|---|
| 補幀開始 | 6.0 s，沒暫停 | 3.2 s，暫停一次後自動繼續 |
| 穩態輸出 | 48.0 fps | 48.0 fps（掉幀 3） |
| seek 後 VapourSynth 重建 | 約 0.94 s | 0.008–0.019 s |
| seek 後恢復補幀 | 2.5–3.3 s | 1.46–1.85 s（RIFE 1.6.18：2.5–2.9 s） |
| underrun ／ 影音不同步 | 24 ／ 10 | 0 ／ 0 |

第一版的兩個錯都是這個測試抓到的，單元測試抓不到：

1. mpv 每次 seek 都重建濾鏡，外掛每次重建 D3D12 裝置、NGX 與 DLSSG 功能（0.88–1.10 s），mpv 核心卡住就爆音。
   外掛現在在行程內保留一個閒置實例（並釘住 DLL），重建只要重置歷史。
2. 「不編 engine 所以不必暫停」是錯的：第一次套用卡 3.7 s（VapourSynth 啟動加 NGX）。撤回特例，和 TensorRT 同一套規則。

## 還沒做的（建議的下一步）

1. **授權，發行前必做**：FM 改 GPL 時加第 7 條附加許可；介面註明使用 NVIDIA DLSS 並放 NVIDIA 商標（啟動畫面或「關於」）；
   網站或宣傳上的商標使用要先送審。
2. **外掛直接吃 YUV**，在 GPU 上做 YUV↔RGB，省掉 zimg 在 CPU 上的轉換（4K 的主要成本），並把上傳與讀回重疊，
   把 4K 3×／4× 拉進即時。10-bit 片源（Hi10P）目前經過 8-bit RGB，DLSSG 的 R10G10B10A2 後備緩衝可以保住精度。
3. **和 RIFE 的畫質並排**、動畫的一拍二與平塗：目前只有合成片。
4. RTX 40 只有 2×、RTX 30 與 AMD 不能用：面板可以在偵測到不支援的顯示卡時把「DLSS」選項灰掉。

## 怎麼重現

```powershell
.\fetch_sdks.ps1
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
build\Release\dlssg_probe.exe pan60.rgba 1920 1080 2 out.rgba --every 2
```

測試片用 ffmpeg 產生：一張有紋理的寬圖，以 `crop=1920:1080:x='n*8'` 做每幀 8 px 的平移，60 fps，輸出 raw RGBA。
`--every 2` 每隔一幀才餵，被跳過的那一幀就是標準答案。mpv 的整合測試用 `--vf=vapoursynth=mpv_probe.vpy` 加上 `--o`
編碼輸出（`DLSSG_PLUGIN` 指向 `build\Release\dlssg.dll`），再用 ffmpeg 的 `psnr` 對照真正的 60 fps 版本。

兩個會讓測試看起來像外掛壞掉的陷阱：

- **測試片要標 `-colorspace bt709`。** 沒標的話 ffmpeg 會用不同的矩陣解讀兩個檔，綠色通道整體偏差，所有幀都只剩 25 dB。
- **`vapoursynth=` 後面不能接 `C:/...` 這種絕對路徑。** mpv 的濾鏡語法把冒號當參數分隔符，`/projects/...` 會被當成
  `buffered-frames` 的值而直接 exit 1。用相對路徑（或 FM 的 `~~/` 寫法）。

環境變數：`DLSSG_PROBE_TRACE=1` 逐步印出並打開 NGX 的日誌（會印到 stdout，在 mpv 裡就是終端機）。
