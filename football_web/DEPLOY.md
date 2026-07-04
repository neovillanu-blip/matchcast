# Deploy MatchCast to Railway

## Prerequisites
- GitHub account (free): https://github.com
- Railway account (free): https://railway.app

---

## Step 1 — Create a GitHub repository

1. Go to https://github.com/new
2. Name it `matchcast` (or anything you want)
3. Set it to **Public**
4. Click **Create repository**

---

## Step 2 — Upload the files to GitHub

The easiest way on Windows (no Git needed):

1. On your new GitHub repo page, click **uploading an existing file**
2. Drag the entire contents of your `football_web` folder into the upload box
   - Select ALL files including: app.py, requirements.txt, Procfile, runtime.txt,
     railway.json, results.csv, goalscorers.csv, mcmc_trace.pkl, README.md,
     DEPLOY.md, .gitignore, and the folders: static/, templates/
3. Click **Commit changes**

> Note: mcmc_trace.pkl is ~10MB — GitHub allows up to 100MB per file, so it's fine.

---

## Step 3 — Deploy on Railway

1. Go to https://railway.app and sign in with GitHub
2. Click **New Project**
3. Click **Deploy from GitHub repo**
4. Select your `matchcast` repository
5. Railway auto-detects Python — click **Deploy Now**

Railway will:
- Install all dependencies from requirements.txt (~3-5 min first time)
- Start the app with gunicorn
- Give you a public URL like `matchcast-production.up.railway.app`

---

## Step 4 — Set environment variables (optional)

In Railway → your project → **Variables**, add:

| Variable | Value | Purpose |
|----------|-------|---------|
| `APP_URL` | `https://your-app.up.railway.app` | Email links |
| `MAIL_SERVER` | `smtp.gmail.com` | Email notifications |
| `MAIL_PORT` | `587` | Email port |
| `MAIL_USERNAME` | `your@gmail.com` | Gmail address |
| `MAIL_PASSWORD` | `your_app_password` | Gmail App Password |

Email is optional — the app works fine without it.

---

## Step 5 — Done

Your app is live. Share the Railway URL.

To update the app later: re-upload changed files to GitHub,
Railway redeploys automatically.

---

## Troubleshooting

**App crashes on start**: Check the Railway logs tab.
Most likely cause: a Python dependency failed to install.

**"Starting up" never finishes**: The mcmc_trace.pkl is loading.
Should resolve in 30-60 seconds. Check /api/status in the browser.

**500 errors**: Check Railway logs for the specific error.
