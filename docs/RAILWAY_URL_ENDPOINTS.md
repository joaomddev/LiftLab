# Railway API — URL-Based Endpoints

## Overview

Two endpoints that accept a **presigned video URL** (Backblaze B2) instead of a multipart file upload. This bypasses Vercel's 4.5 MB body limit.

```
Client → B2 (PUT presigned URL) → Vercel (POST JSON to Railway) → Railway (downloads, trims, transcodes, processes)
```

## Endpoints

### `POST /analyze/full/url`

Same as `/analyze/full` but accepts JSON with `video_url`.

```json
{
  "video_url": "https://s3.us-east-005.backblazeb2.com/...",
  "content_type": "video/mp4",
  "seed_x": 52.0,
  "seed_y": 38.0,
  "seed_frame": 0,
  "show_angles": true,
  "max_duration_sec": 30,
  "auto_detect": true,
  "enable_ai": false,
  "language": "en",
  "trim_start_sec": null,
  "trim_end_sec": null
}
```

### `POST /analyze/body/url`

Same as `/analyze/body` but accepts JSON with `video_url`.

```json
{
  "video_url": "https://s3.us-east-005.backblazeb2.com/...",
  "content_type": "video/mp4",
  "show_angles": true,
  "max_duration_sec": 30,
  "enable_ai": false,
  "language": "en",
  "trim_start_sec": null,
  "trim_end_sec": null
}
```

## Environment Variables (Railway)

```
B2_APPLICATION_KEY_ID=003f944e68a017e0000000006
B2_APPLICATION_KEY=K003/w4WF83C+pQadHWDQ+KsUF3e1q8
B2_BUCKET_ID=2fe9f414be56b87a90b1071e
B2_BUCKET_NAME=athlifyr
B2_BUCKET_URL=https://f003.backblazeb2.com
```

## Error Codes

| Status | When                          |
|--------|-------------------------------|
| 400    | Invalid params / too large    |
| 422    | Validation error              |
| 502    | Download from URL failed      |
| 504    | Download or processing timeout|
