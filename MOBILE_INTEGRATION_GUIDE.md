# 📱 Guia de Integração Mobile — Athlifyr Video Analysis API

> **Versão:** 2.0.0  
> **Base URL:** `https://barbell-path-tracker-production.up.railway.app`  
> **Swagger UI:** https://barbell-path-tracker-production.up.railway.app/docs

---

## ⚠️ IMPORTANTE — Mudanças da v1 para v2

| v1 (removido ❌) | v2 (usar ✅) |
|---|---|
| `POST /detect` | Integrado em `/analyze/full` via `auto_detect=true` |
| `POST /track` | `POST /analyze/full` |
| — | `POST /analyze/body` (novo) |

**Os endpoints `/detect` e `/track` foram removidos.** Toda a lógica está agora em `/analyze/full`.

---

## 📡 Endpoints Disponíveis

| Método | Endpoint | Descrição |
|---|---|---|
| `GET` | `/health` | Verificar se a API está online |
| `POST` | `/analyze/full` | Tracking de barra + pose corporal (vista de perfil) |
| `POST` | `/analyze/body` | Apenas pose corporal, sem barra (qualquer ângulo) |
| `GET` | `/download/{filename}` | Download do vídeo processado |

---

## 🚦 Limites

| Parâmetro | Valor |
|---|---|
| Tamanho máximo do ficheiro | **100 MB** |
| Duração máxima por request | **30 segundos** de vídeo |
| Timeout de processamento | **300 segundos** (definir no cliente!) |
| Formatos suportados | mp4, m4v, mov, avi, mkv, webm, 3gp, flv |

> ⏱️ **Timeout do cliente:** Configurar **mínimo 300 segundos** no HTTP client. O processamento de MediaPipe é pesado.

---

## 1️⃣ Verificar se a API está online

```http
GET /health
```

**Resposta:**

```json
{
  "status": "healthy",
  "version": "2.0.0",
  "opencv_version": "4.9.0"
}
```

---

## 2️⃣ Análise Completa — Barra + Pose (`/analyze/full`)

**Quando usar:** Deadlift, Squat, Clean, Snatch — qualquer exercício com barra em vista de perfil.

```http
POST /analyze/full
Content-Type: multipart/form-data
```

### Parâmetros

| Campo | Tipo | Obrigatório | Default | Descrição |
|---|---|---|---|---|
| `video` | File | ✅ | — | Vídeo de perfil |
| `seed_x` | int | ✅ | — | Coordenada X do toque no disco |
| `seed_y` | int | ✅ | — | Coordenada Y do toque no disco |
| `seed_frame` | int | ❌ | `0` | Frame onde o utilizador tocou |
| `show_angles` | bool | ❌ | `true` | Desenhar ângulos no vídeo |
| `auto_detect` | bool | ❌ | `true` | Refinar centro do disco automaticamente |
| `max_duration_sec` | float | ❌ | `20.0` | Máximo de segundos a processar (máx: 30) |

### Resposta (200 OK)

```json
{
  "success": true,
  "message": "Análise completa! Tracking: ✓, Pose: 95%",
  "video_url": "/download/full_abc12345.mp4",
  "tracking_success": true,
  "auto_detected": true,
  "detected_center_x": 512,
  "detected_center_y": 384,
  "detected_radius": 45,
  "total_travel_px": 580.5,
  "max_vertical_displacement_px": 420.3,
  "max_horizontal_displacement_px": 85.2,
  "frames_processed": 180,
  "frames_with_pose": 171,
  "pose_detection_rate": 95.0,
  "duration_sec": 6.0,
  "average_angles": {
    "left_knee": 145.2,
    "right_knee": 147.8,
    "left_hip": 165.3,
    "right_hip": 163.9,
    "left_elbow": 172.1,
    "right_elbow": 170.5,
    "left_shoulder": 45.2,
    "right_shoulder": 43.8,
    "left_ankle": 88.5,
    "right_ankle": 87.2,
    "torso_inclination": 12.5
  },
  "skeleton_frames": [ "... dados 3D por frame ..." ]
}
```

---

## 3️⃣ Análise Corporal — Apenas Pose (`/analyze/body`)

**Quando usar:** Mobilidade, Yoga, Form check, Stretching — sem barra.

```http
POST /analyze/body
Content-Type: multipart/form-data
```

### Parâmetros

| Campo | Tipo | Obrigatório | Default | Descrição |
|---|---|---|---|---|
| `video` | File | ✅ | — | Vídeo (qualquer ângulo) |
| `show_angles` | bool | ❌ | `true` | Desenhar ângulos no vídeo |
| `max_duration_sec` | float | ❌ | `20.0` | Máximo de segundos a processar (máx: 30) |
| `include_skeleton_3d` | bool | ❌ | `false` | Incluir dados 3D por frame |

> ⚡ **Mais simples!** Não precisa de coordenadas.

### Resposta (200 OK)

```json
{
  "success": true,
  "message": "Análise corporal completa! Pose detectada em 98% dos frames",
  "video_url": "/download/body_xyz98765.mp4",
  "frames_processed": 150,
  "frames_with_pose": 147,
  "pose_detection_rate": 98.0,
  "duration_sec": 5.0,
  "average_angles": {
    "left_knee": 170.5,
    "right_knee": 168.2,
    "torso_inclination": 175.8
  },
  "skeleton_frames": [ "... só presente se include_skeleton_3d=true ..." ]
}
```

---

## 4️⃣ Download do Vídeo Processado

```http
GET /download/{filename}
```

Usar o `video_url` retornado nas respostas anteriores.

> ⏰ Os vídeos são eliminados automaticamente ao fim de **~1 minuto**. Fazer o download imediatamente após receber a `video_url`.

---

## 🔴 Erros

| HTTP | Causa | O que fazer |
|---|---|---|
| `400` | Formato inválido / vídeo demasiado longo / corrompido | Verificar formato e duração |
| `422` | Parâmetro obrigatório em falta | Verificar `seed_x`, `seed_y` |
| `503` | API sobrecarregada | Retry com backoff exponencial (esperar 5-10s) |
| `504` | Timeout >300s | Enviar vídeo mais curto |
| `500` | Erro interno | Reportar ao backend com o body do erro |

---

## 📲 Exemplos de Código

### JavaScript / React Native

```javascript
const BASE_URL = "https://barbell-path-tracker-production.up.railway.app";

// ─── /analyze/full — Barra + Pose ───────────────────────────────────────────
const analyzeFull = async (videoFile, seedX, seedY, seedFrame = 0) => {
  const formData = new FormData();
  formData.append("video", {
    uri: videoFile.uri,
    type: "video/mp4",
    name: "video.mp4",
  });
  formData.append("seed_x", String(seedX));
  formData.append("seed_y", String(seedY));
  formData.append("seed_frame", String(seedFrame));
  formData.append("show_angles", "true");
  formData.append("auto_detect", "true");
  formData.append("max_duration_sec", "20");

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 300_000); // 300s

  try {
    const response = await fetch(`${BASE_URL}/analyze/full`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (!response.ok) {
      const err = await response.json();
      throw new Error(`HTTP ${response.status}: ${err.detail}`);
    }

    const result = await response.json();
    const videoUrl = `${BASE_URL}${result.video_url}`;
    return { ...result, video_url: videoUrl };
  } catch (e) {
    clearTimeout(timeoutId);
    throw e;
  }
};

// ─── /analyze/body — Apenas Pose ────────────────────────────────────────────
const analyzeBody = async (videoFile) => {
  const formData = new FormData();
  formData.append("video", {
    uri: videoFile.uri,
    type: "video/mp4",
    name: "video.mp4",
  });
  formData.append("show_angles", "true");
  formData.append("max_duration_sec", "20");

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 300_000);

  try {
    const response = await fetch(`${BASE_URL}/analyze/body`, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (!response.ok) {
      const err = await response.json();
      throw new Error(`HTTP ${response.status}: ${err.detail}`);
    }

    const result = await response.json();
    return { ...result, video_url: `${BASE_URL}${result.video_url}` };
  } catch (e) {
    clearTimeout(timeoutId);
    throw e;
  }
};
```

---

### Swift (iOS)

```swift
import Foundation

class AthlifyrAPI {
    static let baseURL = "https://barbell-path-tracker-production.up.railway.app"

    // MARK: - /analyze/full — Barra + Pose
    static func analyzeFull(
        videoURL: URL,
        seedX: Int,
        seedY: Int,
        seedFrame: Int = 0,
        completion: @escaping (Result<FullAnalysisResponse, Error>) -> Void
    ) {
        let url = URL(string: "\(baseURL)/analyze/full")!
        var request = URLRequest(url: url, timeoutInterval: 300) // 300s timeout
        request.httpMethod = "POST"

        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()

        // Vídeo
        if let videoData = try? Data(contentsOf: videoURL) {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"video\"; filename=\"video.mp4\"\r\n".data(using: .utf8)!)
            body.append("Content-Type: video/mp4\r\n\r\n".data(using: .utf8)!)
            body.append(videoData)
            body.append("\r\n".data(using: .utf8)!)
        }

        // Campos
        let fields: [String: String] = [
            "seed_x": "\(seedX)",
            "seed_y": "\(seedY)",
            "seed_frame": "\(seedFrame)",
            "show_angles": "true",
            "auto_detect": "true",
            "max_duration_sec": "20"
        ]
        for (key, value) in fields {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(key)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        request.httpBody = body

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 300
        config.timeoutIntervalForResource = 300
        URLSession(configuration: config).dataTask(with: request) { data, response, error in
            if let error = error { completion(.failure(error)); return }
            guard let data = data else { return }
            do {
                let decoder = JSONDecoder()
                decoder.keyDecodingStrategy = .convertFromSnakeCase
                completion(.success(try decoder.decode(FullAnalysisResponse.self, from: data)))
            } catch { completion(.failure(error)) }
        }.resume()
    }

    // MARK: - /analyze/body — Apenas Pose
    static func analyzeBody(
        videoURL: URL,
        completion: @escaping (Result<BodyAnalysisResponse, Error>) -> Void
    ) {
        let url = URL(string: "\(baseURL)/analyze/body")!
        var request = URLRequest(url: url, timeoutInterval: 300)
        request.httpMethod = "POST"

        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        if let videoData = try? Data(contentsOf: videoURL) {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"video\"; filename=\"video.mp4\"\r\n".data(using: .utf8)!)
            body.append("Content-Type: video/mp4\r\n\r\n".data(using: .utf8)!)
            body.append(videoData)
            body.append("\r\n".data(using: .utf8)!)
        }

        for (key, value) in ["show_angles": "true", "max_duration_sec": "20"] {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(key)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        request.httpBody = body

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 300
        config.timeoutIntervalForResource = 300
        URLSession(configuration: config).dataTask(with: request) { data, response, error in
            if let error = error { completion(.failure(error)); return }
            guard let data = data else { return }
            do {
                let decoder = JSONDecoder()
                decoder.keyDecodingStrategy = .convertFromSnakeCase
                completion(.success(try decoder.decode(BodyAnalysisResponse.self, from: data)))
            } catch { completion(.failure(error)) }
        }.resume()
    }
}

// MARK: - Response Models

struct FullAnalysisResponse: Codable {
    let success: Bool
    let message: String
    let videoUrl: String
    let trackingSuccess: Bool
    let autoDetected: Bool?
    let detectedCenterX: Int?
    let detectedCenterY: Int?
    let detectedRadius: Int?
    let totalTravelPx: Double?
    let maxVerticalDisplacementPx: Double?
    let maxHorizontalDisplacementPx: Double?
    let framesProcessed: Int
    let framesWithPose: Int
    let poseDetectionRate: Double
    let durationSec: Double
    let averageAngles: PoseAngles?
}

struct BodyAnalysisResponse: Codable {
    let success: Bool
    let message: String
    let videoUrl: String
    let framesProcessed: Int
    let framesWithPose: Int
    let poseDetectionRate: Double
    let durationSec: Double
    let averageAngles: PoseAngles?
}

struct PoseAngles: Codable {
    let leftKnee: Double?
    let rightKnee: Double?
    let leftHip: Double?
    let rightHip: Double?
    let leftElbow: Double?
    let rightElbow: Double?
    let leftShoulder: Double?
    let rightShoulder: Double?
    let leftAnkle: Double?
    let rightAnkle: Double?
    let torsoInclination: Double?
}
```

---

### Kotlin (Android)

```kotlin
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.asRequestBody
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import java.io.File
import java.util.concurrent.TimeUnit

object AthlifyrAPI {
    private const val BASE_URL = "https://barbell-path-tracker-production.up.railway.app"

    private val client = OkHttpClient.Builder()
        .connectTimeout(60, TimeUnit.SECONDS)
        .writeTimeout(120, TimeUnit.SECONDS)
        .readTimeout(300, TimeUnit.SECONDS) // 300s — processamento pesado
        .build()

    private val gson = Gson()

    // ── /analyze/full — Barra + Pose ──────────────────────────────────────────
    fun analyzeFull(
        videoFile: File,
        seedX: Int,
        seedY: Int,
        seedFrame: Int = 0,
        callback: (Result<FullAnalysisResponse>) -> Unit
    ) {
        val requestBody = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("video", videoFile.name, videoFile.asRequestBody("video/mp4".toMediaType()))
            .addFormDataPart("seed_x", seedX.toString())
            .addFormDataPart("seed_y", seedY.toString())
            .addFormDataPart("seed_frame", seedFrame.toString())
            .addFormDataPart("show_angles", "true")
            .addFormDataPart("auto_detect", "true")
            .addFormDataPart("max_duration_sec", "20")
            .build()

        val request = Request.Builder()
            .url("$BASE_URL/analyze/full")
            .post(requestBody)
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) = callback(Result.failure(e))
            override fun onResponse(call: Call, response: Response) {
                response.use {
                    if (!it.isSuccessful) {
                        callback(Result.failure(IOException("HTTP ${it.code}: ${it.body?.string()}")))
                        return
                    }
                    callback(Result.success(gson.fromJson(it.body?.string(), FullAnalysisResponse::class.java)))
                }
            }
        })
    }

    // ── /analyze/body — Apenas Pose ───────────────────────────────────────────
    fun analyzeBody(
        videoFile: File,
        callback: (Result<BodyAnalysisResponse>) -> Unit
    ) {
        val requestBody = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("video", videoFile.name, videoFile.asRequestBody("video/mp4".toMediaType()))
            .addFormDataPart("show_angles", "true")
            .addFormDataPart("max_duration_sec", "20")
            .build()

        val request = Request.Builder()
            .url("$BASE_URL/analyze/body")
            .post(requestBody)
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) = callback(Result.failure(e))
            override fun onResponse(call: Call, response: Response) {
                response.use {
                    if (!it.isSuccessful) {
                        callback(Result.failure(IOException("HTTP ${it.code}: ${it.body?.string()}")))
                        return
                    }
                    callback(Result.success(gson.fromJson(it.body?.string(), BodyAnalysisResponse::class.java)))
                }
            }
        })
    }
}

// ── Data classes ──────────────────────────────────────────────────────────────

data class FullAnalysisResponse(
    val success: Boolean,
    val message: String,
    @SerializedName("video_url") val videoUrl: String,
    @SerializedName("tracking_success") val trackingSuccess: Boolean,
    @SerializedName("auto_detected") val autoDetected: Boolean?,
    @SerializedName("detected_center_x") val detectedCenterX: Int?,
    @SerializedName("detected_center_y") val detectedCenterY: Int?,
    @SerializedName("detected_radius") val detectedRadius: Int?,
    @SerializedName("total_travel_px") val totalTravelPx: Double?,
    @SerializedName("max_vertical_displacement_px") val maxVerticalDisplacementPx: Double?,
    @SerializedName("max_horizontal_displacement_px") val maxHorizontalDisplacementPx: Double?,
    @SerializedName("frames_processed") val framesProcessed: Int,
    @SerializedName("frames_with_pose") val framesWithPose: Int,
    @SerializedName("pose_detection_rate") val poseDetectionRate: Double,
    @SerializedName("duration_sec") val durationSec: Double,
    @SerializedName("average_angles") val averageAngles: PoseAngles?
)

data class BodyAnalysisResponse(
    val success: Boolean,
    val message: String,
    @SerializedName("video_url") val videoUrl: String,
    @SerializedName("frames_processed") val framesProcessed: Int,
    @SerializedName("frames_with_pose") val framesWithPose: Int,
    @SerializedName("pose_detection_rate") val poseDetectionRate: Double,
    @SerializedName("duration_sec") val durationSec: Double,
    @SerializedName("average_angles") val averageAngles: PoseAngles?
)

data class PoseAngles(
    @SerializedName("left_knee") val leftKnee: Double?,
    @SerializedName("right_knee") val rightKnee: Double?,
    @SerializedName("left_hip") val leftHip: Double?,
    @SerializedName("right_hip") val rightHip: Double?,
    @SerializedName("left_elbow") val leftElbow: Double?,
    @SerializedName("right_elbow") val rightElbow: Double?,
    @SerializedName("left_shoulder") val leftShoulder: Double?,
    @SerializedName("right_shoulder") val rightShoulder: Double?,
    @SerializedName("left_ankle") val leftAnkle: Double?,
    @SerializedName("right_ankle") val rightAnkle: Double?,
    @SerializedName("torso_inclination") val torsoInclination: Double?
)
```

---

### Flutter (Dart)

```dart
import 'dart:convert';
import 'package:http/http.dart' as http;
import 'dart:io';

const _baseUrl = 'https://barbell-path-tracker-production.up.railway.app';

// ── /analyze/full — Barra + Pose ──────────────────────────────────────────────
Future<Map<String, dynamic>> analyzeFull(
  File videoFile,
  int seedX,
  int seedY, {
  int seedFrame = 0,
}) async {
  final request = http.MultipartRequest('POST', Uri.parse('$_baseUrl/analyze/full'));

  request.files.add(await http.MultipartFile.fromPath('video', videoFile.path,
      contentType: MediaType('video', 'mp4')));

  request.fields['seed_x'] = seedX.toString();
  request.fields['seed_y'] = seedY.toString();
  request.fields['seed_frame'] = seedFrame.toString();
  request.fields['show_angles'] = 'true';
  request.fields['auto_detect'] = 'true';
  request.fields['max_duration_sec'] = '20';

  // 300s timeout
  final client = http.Client();
  try {
    final streamedResponse = await client.send(request).timeout(
      const Duration(seconds: 300),
    );
    final body = await streamedResponse.stream.bytesToString();
    if (streamedResponse.statusCode != 200) {
      throw Exception('HTTP ${streamedResponse.statusCode}: $body');
    }
    return jsonDecode(body) as Map<String, dynamic>;
  } finally {
    client.close();
  }
}

// ── /analyze/body — Apenas Pose ───────────────────────────────────────────────
Future<Map<String, dynamic>> analyzeBody(File videoFile) async {
  final request = http.MultipartRequest('POST', Uri.parse('$_baseUrl/analyze/body'));

  request.files.add(await http.MultipartFile.fromPath('video', videoFile.path,
      contentType: MediaType('video', 'mp4')));

  request.fields['show_angles'] = 'true';
  request.fields['max_duration_sec'] = '20';

  final client = http.Client();
  try {
    final streamedResponse = await client.send(request).timeout(
      const Duration(seconds: 300),
    );
    final body = await streamedResponse.stream.bytesToString();
    if (streamedResponse.statusCode != 200) {
      throw Exception('HTTP ${streamedResponse.statusCode}: $body');
    }
    return jsonDecode(body) as Map<String, dynamic>;
  } finally {
    client.close();
  }
}
```

---

## 💡 Fluxo Recomendado na App

### Para exercícios com barra (Deadlift, Squat, Clean…)

```
1. Utilizador grava/seleciona vídeo de perfil
2. App mostra o primeiro frame do vídeo
3. Utilizador toca no disco/barra → app guarda (seedX, seedY, seedFrame)
4. POST /analyze/full  →  mostrar loading (pode demorar até 60s)
5. Resposta com video_url → GET /download/{filename}
6. Mostrar vídeo processado + métricas (ângulos, distância percorrida)
```

### Para exercícios sem barra (Yoga, Mobilidade…)

```
1. Utilizador grava/seleciona vídeo
2. POST /analyze/body  →  mostrar loading
3. Resposta com video_url → GET /download/{filename}
4. Mostrar vídeo processado + ângulos médios
```

### Retry em caso de erro

```javascript
const analyzeWithRetry = async (fn, maxRetries = 2) => {
  for (let i = 0; i <= maxRetries; i++) {
    try {
      return await fn();
    } catch (err) {
      if (i === maxRetries) throw err;
      if (err.message.includes('503')) {
        await new Promise(r => setTimeout(r, (i + 1) * 5000)); // 5s, 10s backoff
      } else {
        throw err; // Erros 4xx não fazer retry
      }
    }
  }
};
```

---

## 🔗 Links Úteis

| Recurso | URL |
|---|---|
| **Swagger UI** | https://barbell-path-tracker-production.up.railway.app/docs |
| **Health Check** | https://barbell-path-tracker-production.up.railway.app/health |
| **OpenAPI Schema** | https://barbell-path-tracker-production.up.railway.app/openapi.json |
| **Documentação Completa** | [docs/API_DOCUMENTATION.md](./docs/API_DOCUMENTATION.md) |
