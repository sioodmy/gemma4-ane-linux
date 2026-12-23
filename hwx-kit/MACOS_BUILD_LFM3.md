# Kompilacja kitu H13G `.hwx` dla LFM3-1.7B + DFlash2 na macOS (M1, ≤ 10 GB wolnego)

Ten poradnik przeprowadza Cię krok po kroku przez jednorazową kompilację szablonów **H13G `.hwx`** dla **`LiquidAI/LFM3-1.7B`** oraz **`LiquidAI/LFM3-1.7B-DFlash2`** na Apple Silicon M1 pod macOS.

Wynikiem jest lekki katalog `kit/` (**bez wag modelu**, ~10–25 MB skompresowanych plików `.hwx.tpl.gz` + `manifest.json`), który możesz przenieść na Asahi/Aurora Linux i udostępniać innym — nikt poza Tobą nie musi wtedy uruchamiać macOS ani robić dual-boota.

> **Uwaga licencyjna:** `LFM3-1.7B` i `LFM3-1.7B-DFlash2` używają licencji **LFM 1.0**. Do repozytorium wrzucaj **wyłącznie** wygenerowany katalog `kit/` (bez wag) — nigdy `models/` ani zrekonstruowanych plików `*.hwx`.

## Szybki start (one-liner)

Skrypt `hwx-kit/compile_macos.sh` sam sprawdza macOS, realne wolne miejsce, `coremlcompiler`, `clang++`, `python3`, tworzy `.venv`, doinstalowuje brakujące paczki (`--no-cache-dir`), buduje `ane_compile_hwx`, uruchamia tryb `--low-disk` z checkpointami i na końcu pakuje `*_weightfree.tar.gz`:

```bash
# LFM3-1.7B + DFlash2:
git clone https://github.com/sioodmy/gemma4-ane-linux.git && cd gemma4-ane-linux && bash hwx-kit/compile_macos.sh lfm3

# Gemma 4 E2B:
bash hwx-kit/compile_macos.sh gemma4

# Oba modele po kolei (lub na dysku zewnętrznym):
OUT_DIR=/Volumes/USB bash hwx-kit/compile_macos.sh both
```

*(Jeśli już masz repo, wystarczy `git pull origin main && bash hwx-kit/compile_macos.sh lfm3` — albo `gemma4` / `both`.)*

---

## 1. Sprawdź realne wolne miejsce na dysku

**Nie ufaj wartości z Ustawień macOS** — wlicza ona dane *purgeable* (cache APFS, snapshoty lokalne), których `coremltools` nie może nadpisać w trakcie `copy_file`. Sprawdź w Terminalu:

```bash
df -h /
diskutil apfs list | grep -E "Capacity (In Use|Not Allocated|Free)"
```

Ile realnie potrzebujesz:
- **Tryb `--low-disk` (2 warstwy/chunk, zalecany):** min. **~3.5–4.5 GB** realnie wolnego (1.28 GB na GGUF-y + ~0.5–0.9 GB chwilowego bufora + swap).
- **Tryb awaryjny (`--low-disk --no-palettize --no-head`):** min. **~2.5–3.0 GB** realnie wolnego.
- Jeśli masz pendrive lub dysk zewnętrzny, dodaj `--out /Volumes/NAZWA_DYSKU/lfm3_h13_kit` — wtedy cały `TMPDIR`, pobrane GGUF-y i pliki pośrednie wylądują poza dyskiem systemowym.

### Szybkie odzyskanie miejsca przed startem (opcjonalnie)

```bash
# Wyczyść cache pip / Homebrew / Xcode (jeśli istnieją)
rm -rf ~/Library/Caches/pip ~/Library/Developer/Xcode/DerivedData/*
brew cleanup -s 2>/dev/null || true

# Usuń lokalne snapshoty Time Machine (często zjadają kilka GB „niewidocznego” miejsca)
tmutil listlocalsnapshots /
# (jeśli jakieś są:)
sudo tmutil thinlocalsnapshots / 5000000000 4

# Opróżnij pamięć / swap pressure
sudo purge
```

---

## 2. Wymagania systemowe na macOS

Sprawdź, czy masz Command Line Tools z `coremlcompiler` i Pythona 3.9+:

```bash
xcode-select -p
xcrun --find coremlcompiler
python3 --version
```

Jeśli `coremlcompiler` nie istnieje, doinstaluj Xcode Command Line Tools (`xcode-select --install`) lub pełnego Xcode (w niektórych wersjach macOS `coremlcompiler` jest dopiero w `/Applications/Xcode.app`). Jeśli używasz pełnego Xcode:

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
```

---

## 3. Pobierz repo i zainstaluj zależności (`--no-cache-dir`)

```bash
git clone https://github.com/sioodmy/gemma4-ane-linux.git
cd gemma4-ane-linux

# Albo jeśli już masz repo:
# git pull origin main
```

Stwórz lekki `venv` i użyj `--no-cache-dir`, żeby `pip` nie zostawił 1–2 GB śmieci w `~/Library/Caches`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir torch coremltools numpy huggingface-hub gguf
```

*(Jeśli masz mało miejsca na `/` i używasz dysku zewnętrznego, utwórz też `.venv` na `/Volumes/NAZWA_DYSKU/`.)*

---

## 4. Uruchom kompilację (z checkpointami i ochroną dysku)

### Wariant A — zalecany dla ≤ 10 GB wolnego miejsca

```bash
python3 hwx-kit/macos_compile_lfm3_dflash2.py \
  --low-disk \
  --out ./lfm3_h13_kit
```

Co się stanie:
- Pobierze oba kompaktowe modele Q4_0 (`LFM3-1.7B-QAD-Q4_0.gguf` 1.0 GB + `LFM3-1.7B-DFlash2-Q4_0.gguf` 222 MB) do `./lfm3_h13_kit/models/`.
- Podzieli target na **12 małych chunków po 2 warstwy** (`target_L0_1` .. `target_L22_23`) + `draft_dflash2` + `lm_head` (**14 chunków łącznie**).
- Przekieruje `TMPDIR` do `./lfm3_h13_kit/tmp/` i **natychmiast usuwa** `.mlpackage`, `_compiled/` i `tmp/` po każdym chunku (również w bloku `finally:` przy błędzie lub `Ctrl+C`).
- Automatycznie buduje lekki helper `ane_compile_hwx` (`hwx-kit/ane_compile_hwx.mm`, przez `dlopen` na `ANECompiler.framework`), który kompiluje `.mlmodelc` (`model.mil` + `weights.bin`) do prawdziwego H13G **`model.hwx` + `status.json`** (bo samo `xcrun coremlcompiler compile` generuje tylko `.mlmodelc`).
- Po każdym ukończonym chunku atomowo zapisuje postęp do `./lfm3_h13_kit/kit/state.json`.

### Wariant B — gdy masz naprawdę mało miejsca (< 4 GB realnie wolne)

```bash
python3 hwx-kit/macos_compile_lfm3_dflash2.py \
  --low-disk \
  --no-palettize \
  --no-head \
  --delete-models-after \
  --out ./lfm3_h13_kit
```

- `--no-palettize`: pomija `cto.palettize_weights()` (eliminuje dodatkowe kopie `weight.bin` w `TMPDIR`).
- `--no-head`: pomija kompilację dużego `lm_head` (po stronie Linuxa i tak działa szybki NEON `Q6_K`).
- `--delete-models-after`: usuwa GGUF-y po skończeniu całej kompilacji.

### Wariant C — na dysku zewnętrznym (najbezpieczniejszy)

```bash
python3 hwx-kit/macos_compile_lfm3_dflash2.py \
  --low-disk \
  --out /Volumes/NAZWA_DYSKU/lfm3_h13_kit
```

---

## 5. Checkpointy, podgląd postępu i wznawianie

Jeśli kompilacja przerwie się (`Ctrl+C`, uśpienie, mało dysku, brak prądu):

```bash
# 1. Sprawdź, które chunki są już GOTOWE:
python3 hwx-kit/macos_compile_lfm3_dflash2.py --low-disk --out ./lfm3_h13_kit --status

# 2. Wyczyść ewentualne pozostałości po przerwanym chunku:
python3 hwx-kit/macos_compile_lfm3_dflash2.py --low-disk --out ./lfm3_h13_kit --clean-tmp

# 3. Wznów dokładnie od miejsca przerwania (powtórz tę samą komendę!):
python3 hwx-kit/macos_compile_lfm3_dflash2.py --low-disk --out ./lfm3_h13_kit
```

Możesz też skompilować pojedynczy chunk, np.:

```bash
python3 hwx-kit/macos_compile_lfm3_dflash2.py --low-disk --out ./lfm3_h13_kit --only draft_dflash2
```

> **Ważne:** przy wznawianiu zachowuj te same flagi (`--low-disk` / `--layers-per-chunk`, `--batch-size`, `--ctx-len`, `--head-vocab`), żeby nazwy i rozmiary chunków w `state.json` się zgadzały.

---

## 6. Szybki test samego grafu (opcjonalnie, bez CoreML)

Jeśli chcesz najpierw sprawdzić, że `torch` i moduły LFM3/DFlash2 działają poprawnie bez uruchamiania `coremlcompiler`:

```bash
python3 hwx-kit/macos_compile_lfm3_dflash2.py --dry-run --out /tmp/lfm3_dry
```

*(Uwaga: `--dry-run` tworzy losowo zainicjalizowane wagi i weryfikuje forward pass oraz kształty wyjść wszystkich chunków.)*

---

## 7. Co przenieść na Linuxa po zakończeniu

Gdy skrypt wypisze `All done! Weight-free kit written to: .../lfm3_h13_kit/kit`:

Sprawdź zawartość:

```bash
ls -lh ./lfm3_h13_kit/kit/
```

Powinny tam być:
- `manifest.json` (`"learned_weights_included": false`)
- `state.json`
- `target_L0_1.hwx.tpl.gz` .. `target_L22_23.hwx.tpl.gz`
- `target_L0_1.status.json` .. `target_L22_23.status.json` *(dokładne kształty i byte-stride'y powierzchni I/O z `coremlcompiler`, potrzebne dla `ane_hwx_replay.c`!)*
- `draft_dflash2.hwx.tpl.gz` + `draft_dflash2.status.json`
- (opcjonalnie) `lm_head.hwx.tpl.gz` + `lm_head.status.json`
- `*.coremldata.bin`

Spakuj sam katalog `kit/` i przenieś na Asahi/Aurora Linux (USB, `scp`, udostępniona partycja albo wrzuć do repozytorium / GitHub Releases):

```bash
tar -czf lfm3_h13_kit_weightfree.tar.gz -C ./lfm3_h13_kit kit
ls -lh lfm3_h13_kit_weightfree.tar.gz
```

Po udanym przeniesieniu możesz zwolnić dysk na macOS:

```bash
rm -rf ./lfm3_h13_kit .venv
```

---

## 8. Weryfikacja i rozpakowanie po stronie Linuxa

Na Asahi/Aurora Linux (w katalogu repo):

```bash
tar -xzf lfm3_h13_kit_weightfree.tar.gz -C ./
python3 hwx-kit/reconstruct_lfm3_kit.py ./kit --verify-only
python3 hwx-kit/reconstruct_lfm3_kit.py ./kit --out build/lfm3_programs
```

Następnie sprawdź sam pojedynczy plik `.hwx` na sprzętowym `/dev/accel/accel0` (wykona też pomiar czasu):

```bash
./build/ane_hwx_run build/lfm3_programs/target_L0_1/model.hwx 10
```

*(Przypomnienie: szablony `.hwx.tpl.gz` mają wyzerowane segmenty wag ze względu na licencję `lfm1.0`. Do pełnego inferencingu z poprawnymi wynikami potrzebny będzie krok wstrzyknięcia lokalnych wag GGUF do zrekonstruowanych plików `.hwx` za pomocą `--recipe` oraz podpięcia chunków w `src/lfm3_ane.c` dla `--backend hwx`.)*

---

## 9. Rozwiązywanie problemów na macOS

| Błąd | Przyczyna | Rozwiązanie |
|---|---|---|
| `No space left on device` w `copy_file` | Za mało *realnego* wolnego miejsca APFS lub zbyt duże kopie `coremltools` | Uruchom `--clean-tmp`, sprawdź `df -h /`, usuń snapshoty `tmutil`, dodaj `--no-palettize --no-head` albo `--out /Volumes/USB/lfm3_h13_kit`. |
| `xcrun: error: unable to find utility "coremlcompiler"` | Brak pełnego Xcode / zły `xcode-select` | Zainstaluj Xcode i wykonaj `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`. |
| `Not enough free disk space for ...` | Preflight guard zatrzymał skrypt zanim zapchał dysk | Postęp jest bezpieczny w `state.json`. Zwolnij miejsce i uruchom dokładnie tę samą komendę ponownie. |
| Wysokie zużycie RAM / mielenie swapu na 8 GB M1 | `ct.convert` + `palettize_weights` w pamięci | Zamknij przeglądarkę/Xcode GUI; użyj `--low-disk --no-palettize`. |
| `dequant_gguf_tensor` błąd przy `token_embd.weight` (`Q6_K`) | Stara wersja pakietu `gguf` | `pip install --no-cache-dir -U gguf` albo dodaj `--no-head`. |
| Błąd `torch.jit.trace` / `ct.convert` na `macOS15` | Starszy `coremltools` lub macOS | Skrypt ma już fallback `macOS15 -> macOS14 -> macOS13`; w razie czego `pip install --no-cache-dir -U coremltools`. |
