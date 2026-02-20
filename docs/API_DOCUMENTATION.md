# 🏋️ Athlifyr Video Analysis API - Documentação Completa

> **Versão:** 2.0.0  
> **Base URL:** `https://barbell-path-tracker-production.up.railway.app`  
> **Swagger UI:** [/docs](https://barbell-path-tracker-production.up.railway.app/docs)

---

## 📑 Índice

1. [Visão Geral](#visão-geral)
2. [Endpoints](#endpoints)
   - [GET /health](#get-health)
   - [POST /analyze/full](#post-analyzefull)
   - [POST /analyze/body](#post-analyzebody)
   - [GET /download/{filename}](#get-downloadfilename)
   - [POST /debug/detect](#post-debugdetect) *(ver [documentação detalhada](DEBUG_DETECT_ENDPOINT.md))*
3. [AI Analysis](#ai-analysis) *(ver [documentação detalhada](AI_ANALYSIS.md))*
4. [Exemplos de Integração](#exemplos-de-integração)
   - [Swift (iOS)](#swift-ios)
   - [Kotlin (Android)](#kotlin-android)
   - [TypeScript/JavaScript](#typescriptjavascript)
   - [Python](#python)
   - [cURL](#curl)
4. [Modelos de Resposta](#modelos-de-resposta)
5. [Códigos de Erro](#códigos-de-erro)
6. [Limites e Restrições](#limites-e-restrições)

---

## Visão Geral

A **Athlifyr Video Analysis API** processa vídeos de fitness para:

| Endpoint        | Descrição                          | Quando Usar                        |
| --------------- | ---------------------------------- | ---------------------------------- |
| `/analyze/full` | Tracking de barra + Pose de perfil | Deadlift, Squat, Clean, Snatch     |
| `/analyze/body` | Apenas pose (corpo inteiro)        | Mobilidade, Stretching, Form check |
| `/debug/detect` | Testar deteção do disco (imagem)   | Debug / verificação antes de análise |

### Características Visuais

- 🟢 **Esqueleto verde néon** `RGB(57, 255, 20)` com linhas espessas
- 🟡 **Articulações amarelas** com pontos grandes
- 📐 **Ângulos em tempo real** com labels grandes
- 🏷️ **Watermark "Athlifyr"** em todos os vídeos

---

## Endpoints

### GET /health

Verificar se a API está online.

**Request:**

```
GET /health
```

**Response (200 OK):**

```json
{
  "status": "healthy",
  "version": "2.0.0",
  "opencv_version": "4.9.0"
}
```

---

### POST /analyze/full

🔥 **Análise Completa** - Combina tracking da barra com pose corporal de perfil.

#### Parâmetros (multipart/form-data)

| Campo              | Tipo  | Obrigatório | Descrição                                          |
| ------------------ | ----- | ----------- | -------------------------------------------------- |
| `video`            | File  | ✅ Sim      | Vídeo de perfil (.mp4, .mov, .avi, .mkv, .webm)    |
| `seed_x`           | int   | ✅ Sim      | Coordenada X onde o user tocou no peso             |
| `seed_y`           | int   | ✅ Sim      | Coordenada Y onde o user tocou no peso             |
| `seed_frame`       | int   | Não         | Frame onde o ponto foi selecionado (default: 0)    |
| `show_angles`      | bool  | Não         | Mostrar ângulos no vídeo (default: true)           |
| `max_duration_sec` | float | Não         | Duração máxima em segundos (default: 20, max: 30) |
| `auto_detect`      | bool  | Não         | Auto-detectar centro do disco (default: true)     |
| `enable_ai`        | bool  | Não         | 🆕 Activar análise AI (default: **false**). Ver [AI_ANALYSIS.md](AI_ANALYSIS.md) |
| `language`         | string| Não         | 🆕 Língua da resposta AI (default: `"pt"`). Opções: `pt`, `en`, `es`, `fr`, `de`, `it` |

#### Resposta de Sucesso (200 OK)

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
  "ai_analysis": null
}
```

> 🆕 O campo `ai_analysis` vem `null` quando `enable_ai=false` (default). Quando `enable_ai=true`, contém a análise AI completa. Ver [AI_ANALYSIS.md](AI_ANALYSIS.md) para a estrutura detalhada.

#### Ideal Para

- 🏋️ **Deadlift** - Ver path da barra e ângulos da anca/joelho
- 🏋️ **Squat** - Analisar profundidade e inclinação do tronco
- 🏋️ **Clean & Jerk** - Tracking do movimento vertical da barra
- 🏋️ **Snatch** - Path completo do levantamento
- 🏋️ **Bench Press** (vista lateral) - Path horizontal da barra

---

### POST /analyze/body

🦴 **Análise Corporal** - Pose estimation completa com **dados 3D para renderização no frontend**.

#### Parâmetros (multipart/form-data)

| Campo                 | Tipo  | Obrigatório | Descrição                                                |
| --------------------- | ----- | ----------- | -------------------------------------------------------- |
| `video`               | File  | ✅ Sim      | Vídeo de qualquer ângulo (.mp4, .mov, .avi, .mkv, .webm) |
| `show_angles`         | bool  | Não         | Mostrar ângulos no vídeo (default: true)                 |
| `max_duration_sec`    | float | Não         | Duração máxima em segundos (default: 20, max: 30)        |
| `include_skeleton_3d` | bool  | Não         | Incluir dados 3D por frame (default: false)              |
| `enable_ai`           | bool  | Não         | 🆕 Activar análise AI (default: **false**). Ver [AI_ANALYSIS.md](AI_ANALYSIS.md) |
| `language`            | string| Não         | 🆕 Língua da resposta AI (default: `"pt"`). Opções: `pt`, `en`, `es`, `fr`, `de`, `it` |

> ⚡ **Mais simples!** Não precisa selecionar ponto - basta enviar o vídeo.

#### Resposta de Sucesso (200 OK)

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
    "back_angle": 175.8
  },
  "skeleton_frames": [
    {
      "frame_width": 1920,
      "frame_height": 1080,
      "landmarks": [
        {
          "name": "nose",
          "index": 0,
          "x": 0.5234,
          "y": 0.1823,
          "z": -0.0145,
          "visibility": 0.998,
          "pixel_x": 1005,
          "pixel_y": 197,
          "world_x": 0.0234,
          "world_y": -0.4521,
          "world_z": 0.8923
        }
      ],
      "bones": [
        {
          "start_index": 11,
          "end_index": 12,
          "start_name": "left_shoulder",
          "end_name": "right_shoulder"
        }
      ]
    }
  ],
  "ai_analysis": null
}
```

> 🆕 O campo `ai_analysis` vem `null` quando `enable_ai=false` (default). Quando `enable_ai=true`, contém a análise AI completa. Ver [AI_ANALYSIS.md](AI_ANALYSIS.md) para a estrutura detalhada.

#### Dados 3D para Renderização

O campo `skeleton_frames` contém dados 3D completos para cada frame, permitindo:

- 🎮 **Renderização 3D** no frontend com Three.js, SceneKit, ou OpenGL
- 🔄 **Reprodução da animação** frame a frame
- 📐 **Visualização multi-ângulo** - rodar o modelo 3D livremente

> 📖 **Guia completo:** Ver [3D_SKELETON_GUIDE.md](./3D_SKELETON_GUIDE.md) para implementações em Three.js, Swift e Kotlin.

#### Ideal Para

- 🧘 **Yoga** - Verificar alinhamento em poses
- 🤸 **Mobilidade** - Analisar amplitude de movimento
- 💪 **Stretching** - Ver ângulos de extensão
- 📐 **Form Check** - Análise de postura geral
- � **Visualização 3D** - Avatar animado no frontend

---

### GET /download/{filename}

Download do vídeo processado.

#### Parâmetros (path)

| Campo      | Tipo   | Descrição                                  |
| ---------- | ------ | ------------------------------------------ |
| `filename` | string | Nome do ficheiro (ex: `full_abc12345.mp4`) |

#### Resposta

- **200 OK**: Retorna o ficheiro de vídeo (video/mp4)
- **404 Not Found**: Vídeo não existe ou expirou

> ⏰ **Nota:** Os vídeos são automaticamente apagados após ~1 minuto. Fazer o download imediatamente após receber a `video_url`.

---

## Exemplos de Integração

### Swift (iOS)

```swift
import Foundation

class AthlifyrAPI {
    static let baseURL = "https://barbell-path-tracker-production.up.railway.app"

    // MARK: - Analyze Full (Barbell + Pose)
    static func analyzeFull(
        videoURL: URL,
        seedX: Int,
        seedY: Int,
        seedFrame: Int = 0,
        completion: @escaping (Result<FullAnalysisResponse, Error>) -> Void
    ) {
        let url = URL(string: "\(baseURL)/analyze/full")!
        var request = URLRequest(url: url)
        request.httpMethod = "POST"

        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()

        // Video file
        let videoData = try! Data(contentsOf: videoURL)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"video\"; filename=\"video.mp4\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: video/mp4\r\n\r\n".data(using: .utf8)!)
        body.append(videoData)
        body.append("\r\n".data(using: .utf8)!)

        // Form fields
        let fields = [
            "seed_x": "\(seedX)",
            "seed_y": "\(seedY)",
            "seed_frame": "\(seedFrame)",
            "show_angles": "true",
            "auto_detect": "true"
        ]

        for (key, value) in fields {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(key)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }

        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        request.httpBody = body

        URLSession.shared.dataTask(with: request) { data, response, error in
            if let error = error {
                completion(.failure(error))
                return
            }

            guard let data = data else {
                completion(.failure(NSError(domain: "", code: -1, userInfo: [NSLocalizedDescriptionKey: "No data"])))
                return
            }

            do {
                let result = try JSONDecoder().decode(FullAnalysisResponse.self, from: data)
                completion(.success(result))
            } catch {
                completion(.failure(error))
            }
        }.resume()
    }

    // MARK: - Analyze Body (Pose Only)
    static func analyzeBody(
        videoURL: URL,
        completion: @escaping (Result<BodyAnalysisResponse, Error>) -> Void
    ) {
        let url = URL(string: "\(baseURL)/analyze/body")!
        var request = URLRequest(url: url)
        request.httpMethod = "POST"

        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()

        // Video file
        let videoData = try! Data(contentsOf: videoURL)
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"video\"; filename=\"video.mp4\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: video/mp4\r\n\r\n".data(using: .utf8)!)
        body.append(videoData)
        body.append("\r\n".data(using: .utf8)!)

        // Form fields
        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"show_angles\"\r\n\r\n".data(using: .utf8)!)
        body.append("true\r\n".data(using: .utf8)!)

        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        request.httpBody = body

        URLSession.shared.dataTask(with: request) { data, response, error in
            if let error = error {
                completion(.failure(error))
                return
            }

            guard let data = data else {
                completion(.failure(NSError(domain: "", code: -1, userInfo: [NSLocalizedDescriptionKey: "No data"])))
                return
            }

            do {
                let result = try JSONDecoder().decode(BodyAnalysisResponse.self, from: data)
                completion(.success(result))
            } catch {
                completion(.failure(error))
            }
        }.resume()
    }

    // MARK: - Download Video
    static func downloadVideo(filename: String, to destinationURL: URL, completion: @escaping (Result<URL, Error>) -> Void) {
        let url = URL(string: "\(baseURL)/download/\(filename)")!

        URLSession.shared.downloadTask(with: url) { tempURL, response, error in
            if let error = error {
                completion(.failure(error))
                return
            }

            guard let tempURL = tempURL else {
                completion(.failure(NSError(domain: "", code: -1, userInfo: [NSLocalizedDescriptionKey: "No file"])))
                return
            }

            do {
                if FileManager.default.fileExists(atPath: destinationURL.path) {
                    try FileManager.default.removeItem(at: destinationURL)
                }
                try FileManager.default.moveItem(at: tempURL, to: destinationURL)
                completion(.success(destinationURL))
            } catch {
                completion(.failure(error))
            }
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

    enum CodingKeys: String, CodingKey {
        case success, message
        case videoUrl = "video_url"
        case trackingSuccess = "tracking_success"
        case autoDetected = "auto_detected"
        case detectedCenterX = "detected_center_x"
        case detectedCenterY = "detected_center_y"
        case detectedRadius = "detected_radius"
        case totalTravelPx = "total_travel_px"
        case maxVerticalDisplacementPx = "max_vertical_displacement_px"
        case maxHorizontalDisplacementPx = "max_horizontal_displacement_px"
        case framesProcessed = "frames_processed"
        case framesWithPose = "frames_with_pose"
        case poseDetectionRate = "pose_detection_rate"
        case durationSec = "duration_sec"
        case averageAngles = "average_angles"
    }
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

    enum CodingKeys: String, CodingKey {
        case success, message
        case videoUrl = "video_url"
        case framesProcessed = "frames_processed"
        case framesWithPose = "frames_with_pose"
        case poseDetectionRate = "pose_detection_rate"
        case durationSec = "duration_sec"
        case averageAngles = "average_angles"
    }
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

    enum CodingKeys: String, CodingKey {
        case leftKnee = "left_knee"
        case rightKnee = "right_knee"
        case leftHip = "left_hip"
        case rightHip = "right_hip"
        case leftElbow = "left_elbow"
        case rightElbow = "right_elbow"
        case leftShoulder = "left_shoulder"
        case rightShoulder = "right_shoulder"
        case leftAnkle = "left_ankle"
        case rightAnkle = "right_ankle"
        case torsoInclination = "torso_inclination"
    }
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
import java.io.IOException

object AthlifyrAPI {
    private const val BASE_URL = "https://barbell-path-tracker-production.up.railway.app"
    private val client = OkHttpClient.Builder()
        .connectTimeout(60, java.util.concurrent.TimeUnit.SECONDS)
        .writeTimeout(120, java.util.concurrent.TimeUnit.SECONDS)
        .readTimeout(120, java.util.concurrent.TimeUnit.SECONDS)
        .build()
    private val gson = Gson()

    // Analyze Full - Barbell + Pose
    fun analyzeFull(
        videoFile: File,
        seedX: Int,
        seedY: Int,
        seedFrame: Int = 0,
        showAngles: Boolean = true,
        autoDetect: Boolean = true,
        callback: (Result<FullAnalysisResponse>) -> Unit
    ) {
        val requestBody = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "video",
                videoFile.name,
                videoFile.asRequestBody("video/mp4".toMediaType())
            )
            .addFormDataPart("seed_x", seedX.toString())
            .addFormDataPart("seed_y", seedY.toString())
            .addFormDataPart("seed_frame", seedFrame.toString())
            .addFormDataPart("show_angles", showAngles.toString())
            .addFormDataPart("auto_detect", autoDetect.toString())
            .build()

        val request = Request.Builder()
            .url("$BASE_URL/analyze/full")
            .post(requestBody)
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                callback(Result.failure(e))
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    if (!it.isSuccessful) {
                        callback(Result.failure(IOException("HTTP ${it.code}: ${it.body?.string()}")))
                        return
                    }

                    val body = it.body?.string() ?: ""
                    val result = gson.fromJson(body, FullAnalysisResponse::class.java)
                    callback(Result.success(result))
                }
            }
        })
    }

    // Analyze Body - Pose Only
    fun analyzeBody(
        videoFile: File,
        showAngles: Boolean = true,
        callback: (Result<BodyAnalysisResponse>) -> Unit
    ) {
        val requestBody = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "video",
                videoFile.name,
                videoFile.asRequestBody("video/mp4".toMediaType())
            )
            .addFormDataPart("show_angles", showAngles.toString())
            .build()

        val request = Request.Builder()
            .url("$BASE_URL/analyze/body")
            .post(requestBody)
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                callback(Result.failure(e))
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    if (!it.isSuccessful) {
                        callback(Result.failure(IOException("HTTP ${it.code}: ${it.body?.string()}")))
                        return
                    }

                    val body = it.body?.string() ?: ""
                    val result = gson.fromJson(body, BodyAnalysisResponse::class.java)
                    callback(Result.success(result))
                }
            }
        })
    }

    // Download processed video
    fun downloadVideo(filename: String, destination: File, callback: (Result<File>) -> Unit) {
        val request = Request.Builder()
            .url("$BASE_URL/download/$filename")
            .get()
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                callback(Result.failure(e))
            }

            override fun onResponse(call: Call, response: Response) {
                response.use {
                    if (!it.isSuccessful) {
                        callback(Result.failure(IOException("HTTP ${it.code}")))
                        return
                    }

                    it.body?.byteStream()?.use { input ->
                        destination.outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }
                    callback(Result.success(destination))
                }
            }
        })
    }
}

// Data Classes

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

### TypeScript/JavaScript

```typescript
const BASE_URL = "https://barbell-path-tracker-production.up.railway.app";

// ==================== INTERFACES ====================

interface PoseAngles {
  left_knee?: number;
  right_knee?: number;
  left_hip?: number;
  right_hip?: number;
  left_elbow?: number;
  right_elbow?: number;
  left_shoulder?: number;
  right_shoulder?: number;
  left_ankle?: number;
  right_ankle?: number;
  torso_inclination?: number;
}

interface FullAnalysisResponse {
  success: boolean;
  message: string;
  video_url: string;
  tracking_success: boolean;
  auto_detected?: boolean;
  detected_center_x?: number;
  detected_center_y?: number;
  detected_radius?: number;
  total_travel_px?: number;
  max_vertical_displacement_px?: number;
  max_horizontal_displacement_px?: number;
  frames_processed: number;
  frames_with_pose: number;
  pose_detection_rate: number;
  duration_sec: number;
  average_angles?: PoseAngles;
}

interface BodyAnalysisResponse {
  success: boolean;
  message: string;
  video_url: string;
  frames_processed: number;
  frames_with_pose: number;
  pose_detection_rate: number;
  duration_sec: number;
  average_angles?: PoseAngles;
}

// ==================== API FUNCTIONS ====================

/**
 * Analyze Full - Barbell Tracking + Pose (Profile View)
 */
async function analyzeFull(
  videoFile: File,
  seedX: number,
  seedY: number,
  options?: {
    seedFrame?: number;
    showAngles?: boolean;
    maxDurationSec?: number;
    autoDetect?: boolean;
  },
): Promise<FullAnalysisResponse> {
  const formData = new FormData();
  formData.append("video", videoFile);
  formData.append("seed_x", seedX.toString());
  formData.append("seed_y", seedY.toString());
  formData.append("seed_frame", (options?.seedFrame ?? 0).toString());
  formData.append("show_angles", (options?.showAngles ?? true).toString());
  formData.append(
    "max_duration_sec",
    (options?.maxDurationSec ?? 60).toString(),
  );
  formData.append("auto_detect", (options?.autoDetect ?? true).toString());

  const response = await fetch(`${BASE_URL}/analyze/full`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || `HTTP ${response.status}`);
  }

  return response.json();
}

/**
 * Analyze Body - Pose Estimation Only (Any Angle)
 */
async function analyzeBody(
  videoFile: File,
  options?: {
    showAngles?: boolean;
    maxDurationSec?: number;
  },
): Promise<BodyAnalysisResponse> {
  const formData = new FormData();
  formData.append("video", videoFile);
  formData.append("show_angles", (options?.showAngles ?? true).toString());
  formData.append(
    "max_duration_sec",
    (options?.maxDurationSec ?? 60).toString(),
  );

  const response = await fetch(`${BASE_URL}/analyze/body`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || `HTTP ${response.status}`);
  }

  return response.json();
}

/**
 * Get full download URL
 */
function getDownloadUrl(videoUrl: string): string {
  return `${BASE_URL}${videoUrl}`;
}

/**
 * Download processed video as Blob
 */
async function downloadVideo(videoUrl: string): Promise<Blob> {
  const response = await fetch(getDownloadUrl(videoUrl));

  if (!response.ok) {
    throw new Error(`Download failed: HTTP ${response.status}`);
  }

  return response.blob();
}

// ==================== USAGE EXAMPLES ====================

// Example 1: Analyze barbell lift (deadlift, squat, etc.)
async function analyzeDeadlift() {
  const fileInput = document.getElementById("video-input") as HTMLInputElement;
  const videoFile = fileInput.files?.[0];

  if (!videoFile) return;

  try {
    // User touched at coordinates (512, 384) on the barbell plate
    const result = await analyzeFull(videoFile, 512, 384, {
      showAngles: true,
      autoDetect: true,
    });

    console.log("Tracking success:", result.tracking_success);
    console.log("Pose detection rate:", result.pose_detection_rate + "%");
    console.log("Video URL:", getDownloadUrl(result.video_url));

    if (result.average_angles) {
      console.log("Hip angle:", result.average_angles.left_hip);
      console.log("Knee angle:", result.average_angles.left_knee);
    }

    // Download and play video
    const videoBlob = await downloadVideo(result.video_url);
    const videoElement = document.getElementById(
      "result-video",
    ) as HTMLVideoElement;
    videoElement.src = URL.createObjectURL(videoBlob);
  } catch (error) {
    console.error("Analysis failed:", error);
  }
}

// Example 2: Analyze body movement (mobility, stretching)
async function analyzeMobility() {
  const fileInput = document.getElementById("video-input") as HTMLInputElement;
  const videoFile = fileInput.files?.[0];

  if (!videoFile) return;

  try {
    // No seed point needed - just send the video!
    const result = await analyzeBody(videoFile, {
      showAngles: true,
    });

    console.log("Pose detection rate:", result.pose_detection_rate + "%");
    console.log("Video URL:", getDownloadUrl(result.video_url));

    // Download and play video
    const videoBlob = await downloadVideo(result.video_url);
    const videoElement = document.getElementById(
      "result-video",
    ) as HTMLVideoElement;
    videoElement.src = URL.createObjectURL(videoBlob);
  } catch (error) {
    console.error("Analysis failed:", error);
  }
}

export {
  analyzeFull,
  analyzeBody,
  downloadVideo,
  getDownloadUrl,
  FullAnalysisResponse,
  BodyAnalysisResponse,
  PoseAngles,
};
```

---

### Python

```python
import requests
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any

BASE_URL = "https://barbell-path-tracker-production.up.railway.app"


@dataclass
class PoseAngles:
    left_knee: Optional[float] = None
    right_knee: Optional[float] = None
    left_hip: Optional[float] = None
    right_hip: Optional[float] = None
    left_elbow: Optional[float] = None
    right_elbow: Optional[float] = None
    left_shoulder: Optional[float] = None
    right_shoulder: Optional[float] = None
    left_ankle: Optional[float] = None
    right_ankle: Optional[float] = None
    torso_inclination: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict]) -> Optional["PoseAngles"]:
        if data is None:
            return None
        return cls(**data)


@dataclass
class FullAnalysisResponse:
    success: bool
    message: str
    video_url: str
    tracking_success: bool
    frames_processed: int
    frames_with_pose: int
    pose_detection_rate: float
    duration_sec: float
    auto_detected: Optional[bool] = None
    detected_center_x: Optional[int] = None
    detected_center_y: Optional[int] = None
    detected_radius: Optional[int] = None
    total_travel_px: Optional[float] = None
    max_vertical_displacement_px: Optional[float] = None
    max_horizontal_displacement_px: Optional[float] = None
    average_angles: Optional[PoseAngles] = None


@dataclass
class BodyAnalysisResponse:
    success: bool
    message: str
    video_url: str
    frames_processed: int
    frames_with_pose: int
    pose_detection_rate: float
    duration_sec: float
    average_angles: Optional[PoseAngles] = None


class AthlifyrAPI:
    """Client for Athlifyr Video Analysis API."""

    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url.rstrip("/")

    def health_check(self) -> Dict[str, Any]:
        """Check if API is healthy."""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

    def analyze_full(
        self,
        video_path: str,
        seed_x: int,
        seed_y: int,
        seed_frame: int = 0,
        show_angles: bool = True,
        max_duration_sec: float = 60.0,
        auto_detect: bool = True
    ) -> FullAnalysisResponse:
        """
        Analyze video with barbell tracking + pose estimation.

        Args:
            video_path: Path to video file
            seed_x: X coordinate of barbell plate
            seed_y: Y coordinate of barbell plate
            seed_frame: Frame where point was selected
            show_angles: Show angle labels on video
            max_duration_sec: Maximum duration to process
            auto_detect: Auto-detect plate center

        Returns:
            FullAnalysisResponse with video URL and metrics
        """
        with open(video_path, "rb") as f:
            files = {"video": (Path(video_path).name, f, "video/mp4")}
            data = {
                "seed_x": seed_x,
                "seed_y": seed_y,
                "seed_frame": seed_frame,
                "show_angles": str(show_angles).lower(),
                "max_duration_sec": max_duration_sec,
                "auto_detect": str(auto_detect).lower()
            }

            response = requests.post(
                f"{self.base_url}/analyze/full",
                files=files,
                data=data,
                timeout=300
            )

        response.raise_for_status()
        result = response.json()

        return FullAnalysisResponse(
            success=result["success"],
            message=result["message"],
            video_url=result["video_url"],
            tracking_success=result["tracking_success"],
            frames_processed=result["frames_processed"],
            frames_with_pose=result["frames_with_pose"],
            pose_detection_rate=result["pose_detection_rate"],
            duration_sec=result["duration_sec"],
            auto_detected=result.get("auto_detected"),
            detected_center_x=result.get("detected_center_x"),
            detected_center_y=result.get("detected_center_y"),
            detected_radius=result.get("detected_radius"),
            total_travel_px=result.get("total_travel_px"),
            max_vertical_displacement_px=result.get("max_vertical_displacement_px"),
            max_horizontal_displacement_px=result.get("max_horizontal_displacement_px"),
            average_angles=PoseAngles.from_dict(result.get("average_angles"))
        )

    def analyze_body(
        self,
        video_path: str,
        show_angles: bool = True,
        max_duration_sec: float = 60.0
    ) -> BodyAnalysisResponse:
        """
        Analyze video with full body pose estimation (no barbell tracking).

        Args:
            video_path: Path to video file
            show_angles: Show angle labels on video
            max_duration_sec: Maximum duration to process

        Returns:
            BodyAnalysisResponse with video URL and metrics
        """
        with open(video_path, "rb") as f:
            files = {"video": (Path(video_path).name, f, "video/mp4")}
            data = {
                "show_angles": str(show_angles).lower(),
                "max_duration_sec": max_duration_sec
            }

            response = requests.post(
                f"{self.base_url}/analyze/body",
                files=files,
                data=data,
                timeout=300
            )

        response.raise_for_status()
        result = response.json()

        return BodyAnalysisResponse(
            success=result["success"],
            message=result["message"],
            video_url=result["video_url"],
            frames_processed=result["frames_processed"],
            frames_with_pose=result["frames_with_pose"],
            pose_detection_rate=result["pose_detection_rate"],
            duration_sec=result["duration_sec"],
            average_angles=PoseAngles.from_dict(result.get("average_angles"))
        )

    def download_video(self, video_url: str, output_path: str) -> str:
        """
        Download processed video.

        Args:
            video_url: URL from analysis response (e.g., "/download/full_abc123.mp4")
            output_path: Where to save the video

        Returns:
            Path to downloaded video
        """
        url = f"{self.base_url}{video_url}"
        response = requests.get(url, stream=True)
        response.raise_for_status()

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        return output_path

    def get_full_url(self, video_url: str) -> str:
        """Get full download URL."""
        return f"{self.base_url}{video_url}"


# ==================== USAGE EXAMPLES ====================

if __name__ == "__main__":
    api = AthlifyrAPI()

    # Check health
    health = api.health_check()
    print(f"API Status: {health['status']}, Version: {health['version']}")

    # Example 1: Analyze deadlift with barbell tracking
    result = api.analyze_full(
        video_path="deadlift.mp4",
        seed_x=512,
        seed_y=384
    )

    print(f"Tracking: {'✓' if result.tracking_success else '✗'}")
    print(f"Pose detection: {result.pose_detection_rate:.1f}%")
    print(f"Video: {api.get_full_url(result.video_url)}")

    if result.average_angles:
        print(f"Hip angle: {result.average_angles.left_hip}°")
        print(f"Knee angle: {result.average_angles.left_knee}°")

    # Download video
    api.download_video(result.video_url, "deadlift_analyzed.mp4")

    # Example 2: Analyze mobility (no barbell needed)
    result = api.analyze_body(video_path="stretching.mp4")

    print(f"Pose detection: {result.pose_detection_rate:.1f}%")
    print(f"Video: {api.get_full_url(result.video_url)}")

    # Download video
    api.download_video(result.video_url, "stretching_analyzed.mp4")
```

---

### cURL

```bash
# Health check
curl https://barbell-path-tracker-production.up.railway.app/health

# Analyze Full (Barbell + Pose)
curl -X POST "https://barbell-path-tracker-production.up.railway.app/analyze/full" \
  -F "video=@deadlift.mp4" \
  -F "seed_x=512" \
  -F "seed_y=384" \
  -F "seed_frame=0" \
  -F "show_angles=true" \
  -F "auto_detect=true"

# Analyze Body (Pose Only)
curl -X POST "https://barbell-path-tracker-production.up.railway.app/analyze/body" \
  -F "video=@stretching.mp4" \
  -F "show_angles=true"

# Download video
curl -o resultado.mp4 "https://barbell-path-tracker-production.up.railway.app/download/full_abc12345.mp4"
```

---

## Modelos de Resposta

### PoseAngles

| Campo               | Tipo   | Descrição                                |
| ------------------- | ------ | ---------------------------------------- |
| `left_knee`         | float? | Ângulo do joelho esquerdo (graus)        |
| `right_knee`        | float? | Ângulo do joelho direito (graus)         |
| `left_hip`          | float? | Ângulo da anca esquerda (graus)          |
| `right_hip`         | float? | Ângulo da anca direita (graus)           |
| `left_elbow`        | float? | Ângulo do cotovelo esquerdo (graus)      |
| `right_elbow`       | float? | Ângulo do cotovelo direito (graus)       |
| `left_shoulder`     | float? | Ângulo do ombro esquerdo (graus)         |
| `right_shoulder`    | float? | Ângulo do ombro direito (graus)          |
| `left_ankle`        | float? | Ângulo do tornozelo esquerdo (graus)     |
| `right_ankle`       | float? | Ângulo do tornozelo direito (graus)      |
| `torso_inclination` | float? | Inclinação do tronco (graus, 0=vertical) |

### FullAnalysisResponse

| Campo                            | Tipo        | Descrição                              |
| -------------------------------- | ----------- | -------------------------------------- |
| `success`                        | bool        | Se o processamento foi bem-sucedido    |
| `message`                        | string      | Mensagem de status                     |
| `video_url`                      | string      | URL relativa para download             |
| `tracking_success`               | bool        | Se o tracking da barra funcionou       |
| `auto_detected`                  | bool?       | Se o centro foi auto-detectado         |
| `detected_center_x`              | int?        | X do centro detectado                  |
| `detected_center_y`              | int?        | Y do centro detectado                  |
| `detected_radius`                | int?        | Raio do disco detectado (px)           |
| `total_travel_px`                | float?      | Distância total percorrida (px)        |
| `max_vertical_displacement_px`   | float?      | Deslocamento vertical máximo (px)      |
| `max_horizontal_displacement_px` | float?      | Deslocamento horizontal máximo (px)    |
| `frames_processed`               | int         | Nº de frames processados               |
| `frames_with_pose`               | int         | Nº de frames com pose detectada        |
| `pose_detection_rate`            | float       | % de frames com pose (0-100)           |
| `duration_sec`                   | float       | Duração do vídeo processado (segundos) |
| `average_angles`                 | PoseAngles? | Ângulos médios das articulações        |

### BodyAnalysisResponse

| Campo                 | Tipo        | Descrição                              |
| --------------------- | ----------- | -------------------------------------- |
| `success`             | bool        | Se o processamento foi bem-sucedido    |
| `message`             | string      | Mensagem de status                     |
| `video_url`           | string      | URL relativa para download             |
| `frames_processed`    | int         | Nº de frames processados               |
| `frames_with_pose`    | int         | Nº de frames com pose detectada        |
| `pose_detection_rate` | float       | % de frames com pose (0-100)           |
| `duration_sec`        | float       | Duração do vídeo processado (segundos) |
| `average_angles`      | PoseAngles? | Ângulos médios das articulações        |

---

## Códigos de Erro

| Código | Descrição        | Causa                                                                       |
| ------ | ---------------- | --------------------------------------------------------------------------- |
| 400    | Bad Request      | Formato de vídeo não suportado, ficheiro muito grande, parâmetros inválidos |
| 404    | Not Found        | Vídeo de download não encontrado (expirou ou não existe)                    |
| 422    | Validation Error | Parâmetros obrigatórios em falta                                            |
| 500    | Server Error     | Erro interno no processamento                                               |

### Exemplo de Erro

```json
{
  "detail": "Formato não suportado: .gif. Permitidos: .mp4, .mov, .avi, .mkv, .webm"
}
```

---

## Limites e Restrições

| Recurso                        | Limite                                               |
| ------------------------------ | ---------------------------------------------------- |
| **Tamanho máximo do ficheiro** | **100 MB**                                           |
| **Duração máxima do vídeo**    | **30 segundos** (parâmetro `max_duration_sec`)       |
| **Duração default processada** | 20 segundos                                          |
| **Formatos aceites**           | .mp4, .m4v, .mov, .avi, .mkv, .webm, .3gp, .flv, .ts |
| **Tempo de retenção do vídeo** | **~1 minuto** (configurável via `VIDEO_RETENTION_SEC`) |
| **Timeout de processamento**   | 300 segundos (configurável via env)                  |
| **Jobs simultâneos**           | 3 (retorna 503 se excedido)                          |
| **Timeout recomendado cliente**| **300 segundos** mínimo                              |

---

## Dicas de Uso

### Para `/analyze/full` (Barbell Tracking)

1. 📹 **Usar vista de perfil** - A câmara deve estar perpendicular ao movimento
2. 🎯 **Tocar no disco/peso** - O user deve tocar no centro do disco da barra
3. 🔄 **Auto-detect ativo** - Deixar `auto_detect=true` para melhor precisão
4. 🏋️ **Iluminação adequada** - Evitar sombras sobre a barra

### Para `/analyze/body` (Pose Only)

1. 📹 **Qualquer ângulo** - Frente, perfil, diagonal - tudo funciona!
2. 👤 **Corpo visível** - O atleta deve estar visível na maior parte do frame
3. 🧍 **Uma pessoa** - Funciona melhor com uma pessoa no vídeo
4. 💡 **Boa iluminação** - Evitar contraluz

---

## Suporte

- 📧 Email: suporte@athlifyr.com
- 📚 Swagger UI: [/docs](https://barbell-path-tracker-production.up.railway.app/docs)
- 🔗 ReDoc: [/redoc](https://barbell-path-tracker-production.up.railway.app/redoc)

---

**© 2026 Athlifyr - Todos os direitos reservados**
