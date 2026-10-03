@echo off
REM Put the Browns report on Cloud Run, with its private data bucket mounted, and
REM the 15-minute scheduler tick that runs its scheduled builds: the preview's
REM Friday evening and closing slots, and the slate's Thursday and Sunday ones.
REM
REM Run from anywhere; it moves to the project root. It needs the gcloud CLI
REM logged in (gcloud auth login), and reads the rest from .env:
REM
REM   GCP_PROJECT    the same project as the Guardians report
REM   ODDS_API_KEY   the shared key (500 credits a month)
REM   BROWNS_BUCKET  optional; defaults to browns-report-<project>
REM   ACCESS_TOKEN   optional; generated and printed if absent -- add it to .env,
REM                  or the next deploy generates a new one and your bookmark
REM                  stops working
REM
REM Why a bucket of its own. The Guardians bucket grants public read to allUsers
REM (checked 2026-09-16), so a report stored there is readable by anyone at a
REM storage.googleapis.com URL, token or no token. This one is created with public
REM access prevention enforced, and the deploy refuses to continue if it is ever
REM found readable by allUsers.
REM
REM Settings, and where they differ from the Guardians deployment:
REM   --cpu-throttling     request-based billing, NOT the Guardians' always-on CPU.
REM                        The scheduler ticks every 15 minutes; with always-on CPU
REM                        the instance would never idle out, and 2 vCPU + 4 GiB
REM                        running all month is about $100. Nothing here needs it:
REM                        a scheduled build runs inside the tick's own open request
REM                        and a phone build inside its open event stream, and CPU
REM                        is allocated while any request is in flight.
REM   --memory 4Gi         files read through the bucket mount count against the
REM                        memory limit; 2Gi was killed mid-build
REM   --timeout 3600       the platform cap; a build's request must outlast it
REM   --max-instances 1    one instance, so the in-process "one build at a time"
REM                        lock holds and two ticks can never build at once
REM
REM The scheduler tick holds its request open while a build runs, which keeps the
REM instance alive; its attempt deadline is the 30-minute maximum. It ticks from
REM 8am to midnight Eastern, which covers every closing window from a 9:30
REM international kickoff to a late Monday night game.

setlocal enabledelayedexpansion
cd /d "%~dp0.."

if not defined SERVICE set "SERVICE=browns-report"
if not defined REGION set "REGION=us-central1"
set "JOB=%SERVICE%-tick"

if not exist ".env" (
  echo Cannot find .env in %CD%. Create it with GCP_PROJECT and ODDS_API_KEY.
  exit /b 1
)

for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
  if /i "%%A"=="GCP_PROJECT"   if not defined PROJECT  set "PROJECT=%%B"
  if /i "%%A"=="BROWNS_BUCKET" if not defined BUCKET   set "BUCKET=%%B"
  if /i "%%A"=="ODDS_API_KEY"  if not defined ODDS_KEY set "ODDS_KEY=%%B"
  if /i "%%A"=="ACCESS_TOKEN"  if not defined TOKEN    set "TOKEN=%%B"
)
if not defined PROJECT (
  for /f "usebackq delims=" %%P in (`gcloud config get-value project 2^>nul`) do set "PROJECT=%%P"
)
if not defined PROJECT goto :noproject
if "%PROJECT%"=="(unset)" goto :noproject
if not defined BUCKET set "BUCKET=browns-report-%PROJECT%"
if not defined ODDS_KEY (
  echo No ODDS_API_KEY in .env. The report deploys without it, but takes no props snapshots.
)

REM ---------------------------------------------------------------- bucket
call gcloud storage buckets describe "gs://%BUCKET%" --project "%PROJECT%" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
  echo Creating the private bucket gs://%BUCKET% ...
  call gcloud storage buckets create "gs://%BUCKET%" --project "%PROJECT%" --location "%REGION%" --uniform-bucket-level-access --public-access-prevention
  if !ERRORLEVEL! NEQ 0 exit /b !ERRORLEVEL!
)
call gcloud storage buckets get-iam-policy "gs://%BUCKET%" --project "%PROJECT%" --format=json | findstr /c:"allUsers" /c:"allAuthenticatedUsers" >nul
if %ERRORLEVEL% EQU 0 (
  echo gs://%BUCKET% is readable by the public. Reports stored there would bypass the token.
  echo Remove the allUsers binding before deploying.
  exit /b 1
)
for /f "usebackq delims=" %%N in (`gcloud projects describe "%PROJECT%" --format^="value(projectNumber)"`) do set "NUMBER=%%N"
call gcloud storage buckets add-iam-policy-binding "gs://%BUCKET%" --project "%PROJECT%" ^
  --member "serviceAccount:!NUMBER!-compute@developer.gserviceaccount.com" ^
  --role roles/storage.objectAdmin >nul
if %ERRORLEVEL% NEQ 0 exit /b %ERRORLEVEL%

REM ---------------------------------------------------------------- token
if not defined TOKEN (
  REM No quotes around the interpreter: a quoted command inside usebackq backticks
  REM was mangled by cmd ("'.venv\Scripts\python.exe" -c "import' is not recognized"),
  REM the token came back empty, and the first deploy went up with no token at all.
  for /f "delims=" %%T in ('.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(24))"') do set "TOKEN=%%T"
  echo Generated an access token. Add this line to .env so the next deploy keeps it:
  echo.
  echo     ACCESS_TOKEN=!TOKEN!
  echo.
)

if not defined TOKEN (
  echo Could not generate an access token. Refusing to deploy a service anyone could use.
  exit /b 1
)

REM ---------------------------------------------------------------- service
echo Deploying %SERVICE% to %REGION% in %PROJECT%, bucket %BUCKET% ...
call gcloud run deploy "%SERVICE%" ^
  --source . ^
  --project "%PROJECT%" ^
  --region "%REGION%" ^
  --platform managed ^
  --allow-unauthenticated ^
  --cpu-throttling ^
  --memory 4Gi ^
  --cpu 2 ^
  --timeout 3600 ^
  --min-instances 0 ^
  --max-instances 1 ^
  --concurrency 8 ^
  --add-volume "name=data,type=cloud-storage,bucket=%BUCKET%" ^
  --add-volume-mount "volume=data,mount-path=/gcs" ^
  --set-env-vars "GCP_PROJECT=%PROJECT%,GCS_BUCKET=%BUCKET%,DATA_DIR=/gcs/data,RAW_ARCHIVE_DIR=/gcs/data/raw,OUTPUT_DIR=/gcs/out,ODDS_API_KEY=%ODDS_KEY%,ACCESS_TOKEN=!TOKEN!"
if %ERRORLEVEL% NEQ 0 (
  echo Deploy failed with exit code %ERRORLEVEL%.
  exit /b %ERRORLEVEL%
)

for /f "usebackq delims=" %%U in (`gcloud run services describe "%SERVICE%" --project "%PROJECT%" --region "%REGION%" --format^="value(status.url)"`) do set "URL=%%U"

REM ---------------------------------------------------------------- scheduler
echo Setting the scheduler tick (every 15 minutes, 8am to midnight Eastern) ...
REM One tick serves both reports: it runs a preview slot if one is due and a
REM slate slot otherwise, so no second job is needed.
call gcloud scheduler jobs describe "%JOB%" --project "%PROJECT%" --location "%REGION%" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
  set "VERB=update"
  set "HEADERFLAG=--update-headers"
) else (
  set "VERB=create"
  set "HEADERFLAG=--headers"
)
call gcloud scheduler jobs !VERB! http "%JOB%" ^
  --project "%PROJECT%" ^
  --location "%REGION%" ^
  --schedule "*/15 8-23 * * *" ^
  --time-zone "America/New_York" ^
  --uri "!URL!/api/tick" ^
  --http-method POST ^
  !HEADERFLAG! "x-access-token=!TOKEN!" ^
  --attempt-deadline 1800s
if %ERRORLEVEL% NEQ 0 (
  echo The service deployed, but the scheduler job did not. Is the Cloud Scheduler API enabled?
  echo     gcloud services enable cloudscheduler.googleapis.com --project %PROJECT%
  exit /b %ERRORLEVEL%
)

echo.
echo Deployed. Bookmark this on your phone -- the token is in the link, and the
echo app sets a cookie from it so the rest of the site works without it:
echo.
echo     !URL!/?k=!TOKEN!
echo.
exit /b 0

:noproject
echo No project found. Put GCP_PROJECT=^<id^> in .env, or run: gcloud config set project ^<id^>
exit /b 1
