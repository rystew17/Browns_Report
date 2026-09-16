@echo off
REM Copy the local data directory into the report's private bucket, once, before
REM the first deploy -- and again whenever the local corpus is ahead of it.
REM
REM Without it the first cloud build downloads eighteen seasons of play-by-play
REM (about 340 MB) through the bucket mount before it can project anything, and
REM the derived caches start cold. With it, the cloud starts where this machine
REM is. The odds logs and ledgers go too, so the credit budget and the
REM closing-line record carry over rather than starting again at zero.
REM
REM rsync only copies what differs, and never deletes anything in the bucket.
REM Run scripts\deploy.cmd first if the bucket does not exist yet.

setlocal enabledelayedexpansion
cd /d "%~dp0.."

for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
  if /i "%%A"=="GCP_PROJECT"   if not defined PROJECT set "PROJECT=%%B"
  if /i "%%A"=="BROWNS_BUCKET" if not defined BUCKET  set "BUCKET=%%B"
)
if not defined PROJECT (
  echo No GCP_PROJECT in .env
  exit /b 1
)
if not defined BUCKET set "BUCKET=browns-report-%PROJECT%"

echo Copying data\ to gs://%BUCKET%/data ...
call gcloud storage rsync data "gs://%BUCKET%/data" --recursive --project "%PROJECT%"
exit /b %ERRORLEVEL%
