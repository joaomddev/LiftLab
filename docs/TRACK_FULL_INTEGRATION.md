# 🔥 Integração do Endpoint `/track/full`

## Análise Completa 2-em-1: Barbell Tracking + Pose Estimation

Este documento explica como integrar o novo endpoint que combina **tracking da barra** com **análise de pose corporal** num único vídeo processado.

---

## 📋 Resumo

O endpoint `/track/full` processa um vídeo e devolve:

- **Linha dourada** a seguir o caminho da barra/peso
- **Esqueleto verde néon** com a pose do atleta
- **Ângulos das articulações** (anca e joelho) em tempo real
- **Watermark "Athlifyr"** no canto inferior direito

**Perfeito para vídeos Instagram-ready!** 🎬

---

## 🌐 URL do Endpoint

```
POST https://barbell-path-tracker-production.up.railway.app/track/full
```

---

## 📤 Request

### Content-Type

```
multipart/form-data
```

### Parâmetros

| Campo              | Tipo    | Obrigatório | Default | Descrição                                     |
| ------------------ | ------- | ----------- | ------- | --------------------------------------------- |
| `video`            | File    | ✅ Sim      | -       | Ficheiro de vídeo (mp4, mov, avi, mkv, webm)  |
| `seed_x`           | Integer | ✅ Sim      | -       | Coordenada X onde o user clicou no peso/disco |
| `seed_y`           | Integer | ✅ Sim      | -       | Coordenada Y onde o user clicou no peso/disco |
| `seed_frame`       | Integer | Não         | `0`     | Frame onde o ponto foi selecionado            |
| `show_angles`      | Boolean | Não         | `true`  | Mostrar ângulos no vídeo                      |
| `max_duration_sec` | Float   | Não         | `60`    | Duração máxima do vídeo (max: 120s)           |
| `auto_detect`      | Boolean | Não         | `true`  | Auto-detectar centro do disco                 |

---

## 📥 Response

### Sucesso (200 OK)

```json
{
  "success": true,
  "message": "Full analysis complete! Tracking: ✓, Pose: 95%",
  "video_url": "/download/full_abc12345.mp4",

  // Informação do Tracking
  "tracking_success": true,
  "auto_detected": true,
  "detected_center_x": 342,
  "detected_center_y": 456,
  "detected_radius": 45,
  "total_travel_px": 523.7,
  "max_vertical_displacement_px": 312.4,
  "max_horizontal_displacement_px": 89.2,

  // Informação da Pose
  "frames_processed": 180,
  "frames_with_pose": 171,
  "pose_detection_rate": 95.0,
  "duration_sec": 6.0,
  "average_angles": {
    "left_elbow": 145.2,
    "right_elbow": null,
    "left_knee": 78.5,
    "right_knee": 82.1,
    "back_angle": 42.3
  }
}
```

### Download do Vídeo Processado

```
GET https://barbell-path-tracker-production.up.railway.app/download/full_abc12345.mp4
```

---

## 💻 Exemplos de Implementação

### Swift (iOS)

```swift
import Foundation

func uploadVideoForFullAnalysis(
    videoURL: URL,
    seedX: Int,
    seedY: Int,
    seedFrame: Int = 0,
    completion: @escaping (Result<FullAnalysisResponse, Error>) -> Void
) {
    let url = URL(string: "https://barbell-path-tracker-production.up.railway.app/track/full")!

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

    // Parameters
    let params: [String: String] = [
        "seed_x": String(seedX),
        "seed_y": String(seedY),
        "seed_frame": String(seedFrame),
        "show_angles": "true",
        "auto_detect": "true",
        "max_duration_sec": "60"
    ]

    for (key, value) in params {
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
            completion(.failure(NSError(domain: "", code: -1)))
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

// Model
struct FullAnalysisResponse: Codable {
    let success: Bool
    let message: String
    let videoUrl: String?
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

struct PoseAngles: Codable {
    let leftElbow: Double?
    let rightElbow: Double?
    let leftKnee: Double?
    let rightKnee: Double?
    let backAngle: Double?

    enum CodingKeys: String, CodingKey {
        case leftElbow = "left_elbow"
        case rightElbow = "right_elbow"
        case leftKnee = "left_knee"
        case rightKnee = "right_knee"
        case backAngle = "back_angle"
    }
}
```

### Kotlin (Android)

```kotlin
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.asRequestBody
import com.google.gson.Gson
import java.io.File

data class FullAnalysisResponse(
    val success: Boolean,
    val message: String,
    val video_url: String?,
    val tracking_success: Boolean,
    val auto_detected: Boolean?,
    val detected_center_x: Int?,
    val detected_center_y: Int?,
    val detected_radius: Int?,
    val total_travel_px: Double?,
    val max_vertical_displacement_px: Double?,
    val max_horizontal_displacement_px: Double?,
    val frames_processed: Int,
    val frames_with_pose: Int,
    val pose_detection_rate: Double,
    val duration_sec: Double,
    val average_angles: PoseAngles?
)

data class PoseAngles(
    val left_elbow: Double?,
    val right_elbow: Double?,
    val left_knee: Double?,
    val right_knee: Double?,
    val back_angle: Double?
)

class AthlifyrApi {
    private val client = OkHttpClient()
    private val gson = Gson()
    private val baseUrl = "https://barbell-path-tracker-production.up.railway.app"

    fun uploadForFullAnalysis(
        videoFile: File,
        seedX: Int,
        seedY: Int,
        seedFrame: Int = 0,
        showAngles: Boolean = true,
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
            .addFormDataPart("auto_detect", "true")
            .addFormDataPart("max_duration_sec", "60")
            .build()

        val request = Request.Builder()
            .url("$baseUrl/track/full")
            .post(requestBody)
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                callback(Result.failure(e))
            }

            override fun onResponse(call: Call, response: Response) {
                response.body?.string()?.let { json ->
                    val result = gson.fromJson(json, FullAnalysisResponse::class.java)
                    callback(Result.success(result))
                }
            }
        })
    }

    fun getVideoDownloadUrl(videoPath: String): String {
        return "$baseUrl$videoPath"
    }
}

// Uso:
val api = AthlifyrApi()
api.uploadForFullAnalysis(
    videoFile = File("/path/to/video.mp4"),
    seedX = 300,
    seedY = 400,
    seedFrame = 0
) { result ->
    result.onSuccess { response ->
        println("Video URL: ${api.getVideoDownloadUrl(response.video_url!!)}")
        println("Pose Detection: ${response.pose_detection_rate}%")
        println("Barbell Travel: ${response.total_travel_px}px")
    }
    result.onFailure { error ->
        println("Error: ${error.message}")
    }
}
```

### TypeScript/JavaScript (Web/React Native)

```typescript
interface PoseAngles {
  left_elbow?: number;
  right_elbow?: number;
  left_knee?: number;
  right_knee?: number;
  back_angle?: number;
}

interface FullAnalysisResponse {
  success: boolean;
  message: string;
  video_url?: string;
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

const BASE_URL = "https://barbell-path-tracker-production.up.railway.app";

async function uploadForFullAnalysis(
  videoFile: File | Blob,
  seedX: number,
  seedY: number,
  seedFrame: number = 0,
  showAngles: boolean = true,
): Promise<FullAnalysisResponse> {
  const formData = new FormData();

  formData.append("video", videoFile, "video.mp4");
  formData.append("seed_x", seedX.toString());
  formData.append("seed_y", seedY.toString());
  formData.append("seed_frame", seedFrame.toString());
  formData.append("show_angles", showAngles.toString());
  formData.append("auto_detect", "true");
  formData.append("max_duration_sec", "60");

  const response = await fetch(`${BASE_URL}/track/full`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }

  return response.json();
}

function getVideoDownloadUrl(videoPath: string): string {
  return `${BASE_URL}${videoPath}`;
}

// Uso com React:
const handleVideoUpload = async (
  file: File,
  clickX: number,
  clickY: number,
) => {
  try {
    setLoading(true);

    const result = await uploadForFullAnalysis(file, clickX, clickY);

    if (result.success && result.video_url) {
      const downloadUrl = getVideoDownloadUrl(result.video_url);
      setProcessedVideoUrl(downloadUrl);

      // Mostrar métricas ao user
      setMetrics({
        poseDetection: result.pose_detection_rate,
        barbellTravel: result.total_travel_px,
        kneeAngle: result.average_angles?.left_knee,
        hipAngle: result.average_angles?.back_angle,
      });
    }
  } catch (error) {
    console.error("Upload failed:", error);
  } finally {
    setLoading(false);
  }
};
```

---

## 🎯 Fluxo de UX Recomendado

### 1. Gravação/Seleção do Vídeo

- User grava ou seleciona um vídeo de perfil (vista lateral)
- Idealmente 5-30 segundos de duração
- Boa iluminação para melhor deteção

### 2. Seleção do Ponto Inicial

- Mostrar o **primeiro frame** do vídeo
- User toca/clica **em qualquer parte do disco/peso**
- Guardar as coordenadas `(x, y)` do toque

```
┌─────────────────────────────┐
│                             │
│     👆 User toca aqui       │
│        no disco             │
│           ⚫                │
│          /  \               │
│         🏋️                  │
│        /    \               │
│                             │
└─────────────────────────────┘
```

### 3. Envio para Processamento

- Mostrar loading/progress
- Tempo estimado: 10-30 segundos (depende do tamanho)
- Possível mostrar mensagem: "A analisar o teu movimento..."

### 4. Apresentação do Resultado

- Reproduzir vídeo processado
- Mostrar métricas:
  - ✅ Taxa de deteção de pose
  - 📏 Distância percorrida pela barra
  - 📐 Ângulos médios (joelho, anca)
- Opção de partilhar/guardar

---

## ⚠️ Notas Importantes

### Limitações

- **Duração máxima**: 120 segundos
- **Tamanho máximo**: 500 MB
- **Formatos suportados**: mp4, mov, avi, mkv, webm

### Melhores Práticas

1. **Vista lateral** - O vídeo deve ser gravado de perfil
2. **Corpo inteiro visível** - Incluir da cabeça aos pés
3. **Disco/peso visível** - Deve ser circular e distinguível
4. **Boa iluminação** - Evitar contra-luz

### Tratamento de Erros

```json
// Vídeo muito longo
{
  "detail": "Video duration exceeds maximum of 120 seconds"
}

// Ficheiro muito grande
{
  "detail": "File too large. Maximum size: 500 MB"
}

// Formato não suportado
{
  "detail": "Unsupported file type: .gif. Allowed: .mp4, .mov, .avi, .mkv, .webm"
}

// Tracking falhou (barra não detetada)
{
  "success": true,
  "tracking_success": false,
  "message": "Full analysis complete! Tracking: ✗, Pose: 92%"
}
```

---

## 🧪 Testar com cURL

```bash
curl -X POST "https://barbell-path-tracker-production.up.railway.app/track/full" \
  -F "video=@/path/to/video.mp4" \
  -F "seed_x=300" \
  -F "seed_y=400" \
  -F "seed_frame=0" \
  -F "show_angles=true" \
  -F "auto_detect=true" \
  -F "max_duration_sec=60"
```

---

## 📞 Suporte

Dúvidas? Contacta a equipa de backend:

- Slack: #athlifyr-api
- Email: backend@athlifyr.com

---

**Última atualização**: Fevereiro 2026  
**Versão da API**: 1.1.0
