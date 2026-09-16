#!/usr/bin/env bash
# Put the Browns report on Cloud Run, with its private data bucket mounted, and
# the 15-minute scheduler tick that runs its two scheduled builds. The same
# steps as deploy.cmd; see that file for why each is what it is -- in short:
# the Guardians bucket is public, so this report keeps its own, private one, and
# CPU is billed per request (not always on), or 15-minute ticks cost ~$100/month.

set -euo pipefail
cd "$(dirname "$0")/.."

SERVICE="${SERVICE:-browns-report}"
REGION="${REGION:-us-central1}"
JOB="${SERVICE}-tick"

env_value() { grep -E "^$1=" .env 2>/dev/null | cut -d= -f2- | tr -d '\r' || true; }

PROJECT="${PROJECT:-$(env_value GCP_PROJECT)}"
if [[ -z "${PROJECT}" ]]; then
  PROJECT="$(gcloud config get-value project 2>/dev/null || true)"
fi
if [[ -z "${PROJECT}" || "${PROJECT}" == "(unset)" ]]; then
  echo "No project found. Put GCP_PROJECT=<id> in .env." >&2; exit 1
fi
BUCKET="${BUCKET:-$(env_value BROWNS_BUCKET)}"
BUCKET="${BUCKET:-browns-report-${PROJECT}}"
ODDS_KEY="${ODDS_KEY:-$(env_value ODDS_API_KEY)}"
TOKEN="${ACCESS_TOKEN:-$(env_value ACCESS_TOKEN)}"
if [[ -z "${ODDS_KEY}" ]]; then
  echo "No ODDS_API_KEY in .env. The report deploys without it, but takes no props snapshots."
fi

# Bucket: private, and verified private.
if ! gcloud storage buckets describe "gs://${BUCKET}" --project "${PROJECT}" >/dev/null 2>&1; then
  echo "Creating the private bucket gs://${BUCKET} ..."
  gcloud storage buckets create "gs://${BUCKET}" --project "${PROJECT}" --location "${REGION}" \
    --uniform-bucket-level-access --public-access-prevention
fi
if gcloud storage buckets get-iam-policy "gs://${BUCKET}" --project "${PROJECT}" --format=json \
    | grep -qE 'allUsers|allAuthenticatedUsers'; then
  echo "gs://${BUCKET} is readable by the public; reports there would bypass the token." >&2
  exit 1
fi
NUMBER="$(gcloud projects describe "${PROJECT}" --format='value(projectNumber)')"
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --project "${PROJECT}" \
  --member "serviceAccount:${NUMBER}-compute@developer.gserviceaccount.com" \
  --role roles/storage.objectAdmin >/dev/null

if [[ -z "${TOKEN}" ]]; then
  TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
  echo "Generated an access token. Add this line to .env so the next deploy keeps it:"
  echo
  echo "    ACCESS_TOKEN=${TOKEN}"
  echo
fi

if [[ ${#TOKEN} -lt 20 ]]; then
  echo "No usable access token. Refusing to deploy a service anyone could use." >&2; exit 1
fi

echo "Deploying ${SERVICE} to ${REGION} in ${PROJECT}, bucket ${BUCKET} ..."
gcloud run deploy "${SERVICE}" \
  --source . \
  --project "${PROJECT}" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --cpu-throttling \
  --memory 4Gi \
  --cpu 2 \
  --timeout 3600 \
  --min-instances 0 \
  --max-instances 1 \
  --concurrency 8 \
  --add-volume "name=data,type=cloud-storage,bucket=${BUCKET}" \
  --add-volume-mount "volume=data,mount-path=/gcs" \
  --set-env-vars "GCP_PROJECT=${PROJECT},GCS_BUCKET=${BUCKET},DATA_DIR=/gcs/data,RAW_ARCHIVE_DIR=/gcs/data/raw,OUTPUT_DIR=/gcs/out,ODDS_API_KEY=${ODDS_KEY},ACCESS_TOKEN=${TOKEN}"

URL="$(gcloud run services describe "${SERVICE}" --project "${PROJECT}" --region "${REGION}" \
  --format='value(status.url)')"

echo "Setting the scheduler tick (every 15 minutes, 8am to midnight Eastern) ..."
if gcloud scheduler jobs describe "${JOB}" --project "${PROJECT}" --location "${REGION}" >/dev/null 2>&1; then
  verb=update; header_flag=--update-headers
else
  verb=create; header_flag=--headers
fi
gcloud scheduler jobs "${verb}" http "${JOB}" \
  --project "${PROJECT}" \
  --location "${REGION}" \
  --schedule "*/15 8-23 * * *" \
  --time-zone "America/New_York" \
  --uri "${URL}/api/tick" \
  --http-method POST \
  "${header_flag}" "x-access-token=${TOKEN}" \
  --attempt-deadline 1800s

echo
echo "Deployed. Bookmark this on your phone -- the token is in the link:"
echo
echo "    ${URL}/?k=${TOKEN}"
