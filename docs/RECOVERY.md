# Wiederherstellung / Disaster Recovery

Ziel: Fällt der Rechner aus (Platte kaputt, Neuinstallation, neuer PC), läuft OneGPU nach
dieser Anleitung wieder genauso wie vorher.

## Was wohin gehört

| Teil | Wo es liegt | Wie es zurückkommt |
|---|---|---|
| Programmcode | dieses Git-Repo | `git clone` |
| Modelle (~47 GB) | Hugging Face | `scripts/download_models.sh` (lädt exakt dieselben Dateien) |
| ComfyUI-Container + GGUF-Erweiterung | Docker Hub / GitHub | `scripts/setup_comfyui.sh` |
| **Persönliche Konfiguration** (`config.toml`) | **nicht im Repo** → Backup | aus dem Backup kopieren |
| **Geheimnisse** (`data/token`, `data/credentials.json`) | **nicht im Repo** → Backup | aus dem Backup kopieren |
| Zusätzliche Dienste (llama-server, TTS …) | eigene Projekte / systemd-Units | Units aus dem Backup, Modelle neu laden |
| Erzeugte Bilder/Videos | `<comfyui>/storage-user/output` | eigenes Backup, falls gewünscht |

Mit Token und `credentials.json` aus dem Backup bleiben Dashboard-Passwort und MCP-Token gleich –
angebundene KI-Agenten müssen nicht neu eingerichtet werden.

## Backup erstellen

```bash
sudo scripts/backup_config.sh /pfad/zum/backup      # erzeugt onegpu-backup-<datum>.tar.gz
```

Enthält `config.toml`, `data/` (Token, Login-Hash), die systemd-Units aller konfigurierten
Dienste und eine Liste der vorhandenen Modelldateien. **Die Datei enthält Zugangsdaten** –
nur an einem privaten Ort ablegen (z. B. eigene Nextcloud), nie ins Git-Repo.

## Neuaufbau Schritt für Schritt

1. **Grundsystem:** Linux (getestet: Debian), NVIDIA-Treiber, Docker, NVIDIA Container Toolkit,
   Python ≥ 3.11, git, curl.
   Prüfen: `nvidia-smi` und `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`.
2. **Code holen:** `git clone <repo> ~/onegpu && cd ~/onegpu`
3. **ComfyUI:** `sudo scripts/setup_comfyui.sh /opt/comfyui`
4. **Modelle:** `sudo scripts/download_models.sh /opt/comfyui/storage-models/models`
   (dauert je nach Leitung 1–3 h; abgebrochene Downloads setzen beim erneuten Start fort)
5. **Backup einspielen:**
   ```bash
   sudo mkdir -p /opt/onegpu && sudo tar -xzf onegpu-backup-*.tar.gz -C /opt/onegpu
   ```
   Liegen im Backup unter `systemd/` weitere Units (llama-server, TTS), diese nach
   `/etc/systemd/system/` kopieren – die zugehörigen Programme/Modelle müssen separat
   wieder installiert werden (siehe deren eigene Doku).
6. **Installieren:** `sudo deploy/install.sh` – nutzt die vorhandene `config.toml` und `data/`.
7. **Prüfen:** Dashboard öffnen, auf ComfyUI schalten, ein Testbild erzeugen.

## Schnellcheck nach dem Neuaufbau

```bash
systemctl status onegpu
curl -s -H "X-OneGPU-Token: $(sudo cat /opt/onegpu/data/token)" http://<bind>:8189/api/status
```
