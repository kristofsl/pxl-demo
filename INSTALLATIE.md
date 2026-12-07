# Installatie op je laptop

Van een lege laptop naar een draaiende notebook. Drie stappen, daarna werkt alles.

| | |
|---|---|
| **Nodig** | Python 3.10 of nieuwer (ontwikkeld op 3.13), git, ~4 GB schijfruimte |
| **Duur** | 10 tot 20 minuten, vooral wachten op downloads |

---

## 1. Python installeren

**macOS** — via [Homebrew](https://brew.sh):

```bash
brew install python git
```

**Windows** — haal Python van [python.org/downloads](https://www.python.org/downloads/).
Zet bij het installeren **"Add python.exe to PATH"** aan; vergeet je dat, dan vindt je
terminal Python later niet. Installeer daarnaast [Git for Windows](https://git-scm.com/download/win),
dat Git Bash meebrengt. Zie ook [Windows](#windows) onderaan.

**Linux** — `sudo apt install python3 python3-venv git`

Controleren:

```bash
python3 --version
```

Krijg je `3.10` of hoger, dan ben je klaar met deze stap.

## 2. Het lesmateriaal ophalen

```bash
git clone https://github.com/kristofsl/pxl-demo.git && cd pxl-demo
```

## 3. Een topic starten

```bash
cd 01-eerste-model && ./start.sh
```

Meer hoef je niet te doen. Dat script maakt de virtual environment aan, installeert de
pakketten, haalt de data op en opent JupyterLab op http://localhost:8881.

De eerste keer duurt het installeren een paar minuten. Daarna start hetzelfde commando
binnen enkele seconden: het script onthoudt een vingerafdruk van `requirements.txt` en
slaat de installatie over zolang die niet verandert.

Alle vijf tegelijk kan ook, vanuit de hoofdmap:

```bash
./start-alles.sh
```

Stoppen doe je met Ctrl-C in datzelfde venster, of van elders met `./start-alles.sh stop`.

---

## Wat is die virtual environment?

Elk topic heeft een eigen map `.venv/` met zijn eigen Python en zijn eigen pakketten.
Topic 3 gebruikt PyTorch, topic 4 TensorFlow — twee zware bibliotheken die elkaar in één
gedeelde installatie in de weg lopen. Gescheiden houden kost wat schijfruimte en lost dat
hele probleem op.

Gevolg voor jou: **het pad `.venv/bin/` is wat telt**, niet wat `python` of `jupyter` op je
systeem is. Dat is ook precies waar bijna alle problemen vandaan komen.

```bash
.venv/bin/python     # de Python van dit topic
.venv/bin/pip        # installeert in dit topic
.venv/bin/jupyter    # ziet de pakketten van dit topic
```

De `.venv`-mappen staan niet in git — die maak je lokaal aan, op elke laptop opnieuw.

## Liever met de hand

Dit is exact wat `start.sh` voor je doet:

```bash
cd 01-eerste-model
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab eerste-model.ipynb
```

Wil je exact dezelfde versies als op het scherm in de les, gebruik dan
`requirements-lock.txt` in plaats van `requirements.txt`.

Controleren of de hele notebook van boven naar onder draait:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace eerste-model.ipynb
```

## Windows

De `.sh`-scripts zijn bash-scripts. Twee werkende routes:

- **WSL** (aanbevolen): `wsl --install` in PowerShell, daarna werkt alles hierboven
  ongewijzigd binnen Ubuntu.
- **Met de hand**, in PowerShell. De paden zien er anders uit:

  ```powershell
  cd 01-eerste-model
  python -m venv .venv
  .venv\Scripts\pip install -r requirements.txt
  .venv\Scripts\jupyter lab eerste-model.ipynb
  ```

  Dus `python` in plaats van `python3`, en `.venv\Scripts\` in plaats van `.venv/bin/`.

## Als het misgaat

| Symptoom | Oorzaak en oplossing |
|---|---|
| `ModuleNotFoundError: No module named 'sklearn'` | Je draait de systeem-Jupyter in plaats van die van het topic. Start via `.venv/bin/jupyter lab`, of gewoon via `./start.sh`. |
| `permission denied: ./start.sh` | Het uitvoerrecht is kwijt na downloaden. `chmod +x start.sh` |
| `Port 8881 is already in use` | Dat topic draait al. Kijk op http://localhost:8881, of stop het oude venster. |
| Jupyter start niet meer na hernoemen of verplaatsen van de map | Een venv bevat absolute paden. `rm -rf .venv` en opnieuw `./start.sh` — dat merkt het trouwens zelf op. |
| `python3: command not found` op Windows | Daar heet het `python`. Of gebruik WSL. |
| Installatie hangt bij torch of tensorflow | Dat zijn downloads van honderden MB's. Even geduld; op een trage verbinding duurt dit minuten. |
