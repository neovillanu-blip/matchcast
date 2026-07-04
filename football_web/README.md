# Football Predictor — Web App

Predictor de partidos internacionales con modelo Bayesiano de Poisson + MCMC.

## Instalación

```bash
pip install -r requirements.txt
```

## Correr localmente

```bash
python app.py
```

Abrí http://127.0.0.1:5000 en el navegador.

La primera vez tarda 2-5 minutos en entrenar el MCMC.
Las siguientes veces carga el trace guardado (mcmc_trace.pkl) instantáneamente.

## Publicar

**Railway (recomendado — gratis):**
1. Subí la carpeta a un repo de GitHub
2. Entrá a railway.app → New Project → Deploy from GitHub
3. Railway detecta Flask automáticamente

**Render:**
1. Subí a GitHub
2. render.com → New Web Service → conectá el repo
3. Start command: `python app.py`

**Heroku:**
```bash
heroku create
git push heroku main
```

## Estructura

```
football_web/
├── app.py              ← Backend Flask + modelo
├── requirements.txt
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/app.js
```

## Email notifications (optional)

To enable email notifications when a match result is resolved, set these environment variables before running:

```bash
# Windows
set MAIL_SERVER=smtp.gmail.com
set MAIL_PORT=587
set MAIL_USERNAME=your@gmail.com
set MAIL_PASSWORD=your_app_password

# Mac/Linux
export MAIL_SERVER=smtp.gmail.com
export MAIL_PORT=587
export MAIL_USERNAME=your@gmail.com
export MAIL_PASSWORD=your_app_password

python app.py
```

For Gmail, use an App Password (Google Account → Security → 2-Step Verification → App passwords).

If not configured, predictions still save and auto-resolve — users just won't get email notifications.

## Leaderboard

Users enter their name and email in the left panel before saving predictions.
Once 3+ predictions are resolved, they appear on the Leaderboard tab ranked by accuracy.
