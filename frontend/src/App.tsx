import { useState } from "react";
import axios from "axios";
import { useDropzone } from "react-dropzone";

const API = "http://localhost:8000";

interface Result {
  session_id: string;
  stroke_detected: boolean;
  lesion_volume_ml: number;
  onset_hours_ago: number;
  tpa_eligible: boolean;
  confidence_pct: number;
  heatmap_base64: string;
}

function FileDropzone({
  label,
  file,
  onDrop,
}: {
  label: string;
  file: File | null;
  onDrop: (f: File) => void;
}) {
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: { "application/gzip": [".gz"], "application/octet-stream": [".nii"] },
    multiple: false,
    onDrop: (files) => files[0] && onDrop(files[0]),
  });

  return (
    <div
      {...getRootProps()}
      style={{
        border: `2px dashed ${file ? "#00ff88" : isDragActive ? "#4fa3ff" : "#444"}`,
        borderRadius: 10,
        padding: "20px",
        textAlign: "center",
        cursor: "pointer",
        background: file ? "#0a2a1a" : "#111",
        transition: "all 0.2s",
      }}
    >
      <input {...getInputProps()} />
      <div style={{ fontSize: 28 }}>{file ? "✅" : "📂"}</div>
      <div style={{ color: "#aaa", fontSize: 13, marginTop: 6 }}>{label}</div>
      <div style={{ color: file ? "#00ff88" : "#555", fontSize: 12, marginTop: 4 }}>
        {file ? file.name : "Drop .nii.gz file here"}
      </div>
    </div>
  );
}

export default function App() {
  const [dwi, setDwi] = useState<File | null>(null);
  const [flair, setFlair] = useState<File | null>(null);
  const [adc, setAdc] = useState<File | null>(null);
  const [status, setStatus] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<Result | null>(null);

  const allFilesReady = dwi && flair && adc;

  async function runAnalysis() {
    if (!dwi || !flair || !adc) return;
    setLoading(true);
    setResult(null);

    try {
      // Step 1: Upload files
      setStatus("Uploading MRI scans...");
      const form = new FormData();
      form.append("dwi", dwi);
      form.append("flair", flair);
      form.append("adc", adc);

      const uploadRes = await axios.post(`${API}/upload-mri`, form);
      const { session_id } = uploadRes.data;

      // Step 2: Run prediction
      setStatus("Running AI analysis... this may take 30–60 seconds");
      const predictRes = await axios.post(`${API}/predict-stroke/${session_id}`);
      setResult(predictRes.data);
      setStatus("Analysis complete!");
    } catch (err: any) {
      setStatus(`Error: ${err.response?.data?.detail || err.message}`);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ minHeight: "100vh", background: "#0a0a0a", color: "#fff", fontFamily: "system-ui, sans-serif" }}>
      {/* Header */}
      <div style={{ background: "#111", borderBottom: "1px solid #222", padding: "18px 40px", display: "flex", alignItems: "center", gap: 12 }}>
        <span style={{ fontSize: 28 }}>🧠</span>
        <div>
          <div style={{ fontWeight: 700, fontSize: 18 }}>StrokeAI</div>
          <div style={{ color: "#555", fontSize: 12 }}>Ischemic Stroke Detection & Treatment Prediction</div>
        </div>
      </div>

      <div style={{ maxWidth: 900, margin: "0 auto", padding: "40px 20px" }}>
        {/* Upload Section */}
        <div style={{ background: "#111", borderRadius: 14, padding: 30, marginBottom: 24, border: "1px solid #222" }}>
          <h2 style={{ margin: "0 0 6px", fontSize: 16, color: "#fff" }}>Upload MRI Scans</h2>
          <p style={{ color: "#555", fontSize: 13, margin: "0 0 20px" }}>Upload DWI, FLAIR, and ADC modalities in NIfTI format (.nii.gz)</p>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16, marginBottom: 24 }}>
            <FileDropzone label="DWI (Diffusion Weighted)" file={dwi} onDrop={setDwi} />
            <FileDropzone label="FLAIR" file={flair} onDrop={setFlair} />
            <FileDropzone label="ADC Map" file={adc} onDrop={setAdc} />
          </div>

          <button
            onClick={runAnalysis}
            disabled={!allFilesReady || loading}
            style={{
              width: "100%",
              padding: "14px",
              borderRadius: 10,
              border: "none",
              background: allFilesReady && !loading ? "#2563eb" : "#1a1a1a",
              color: allFilesReady && !loading ? "#fff" : "#444",
              fontSize: 15,
              fontWeight: 600,
              cursor: allFilesReady && !loading ? "pointer" : "not-allowed",
              transition: "all 0.2s",
            }}
          >
            {loading ? "⏳ Analyzing..." : "🔍 Run Stroke Analysis"}
          </button>

          {status && (
            <div style={{ marginTop: 12, padding: "10px 16px", background: "#0a1628", borderRadius: 8, color: "#4fa3ff", fontSize: 13 }}>
              {status}
            </div>
          )}
        </div>

        {/* Results Section */}
        {result && (
          <div style={{ background: "#111", borderRadius: 14, padding: 30, border: "1px solid #222" }}>
            <h2 style={{ margin: "0 0 20px", fontSize: 16 }}>Analysis Results</h2>

            {/* Result Cards */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginBottom: 24 }}>
              {[
                {
                  label: "Stroke Detected",
                  value: result.stroke_detected ? "YES" : "NO",
                  color: result.stroke_detected ? "#ff4444" : "#00ff88",
                },
                {
                  label: "Lesion Volume",
                  value: `${result.lesion_volume_ml} mL`,
                  color: "#4fa3ff",
                },
                {
                  label: "Onset Estimate",
                  value: `${result.onset_hours_ago} hrs ago`,
                  color: "#ffaa00",
                },
                {
                  label: "tPA Eligible",
                  value: result.tpa_eligible ? `YES (${result.confidence_pct}%)` : `NO (${result.confidence_pct}%)`,
                  color: result.tpa_eligible ? "#00ff88" : "#ff4444",
                },
              ].map((card) => (
                <div key={card.label} style={{ background: "#0a0a0a", borderRadius: 10, padding: "16px", border: "1px solid #222", textAlign: "center" }}>
                  <div style={{ color: "#555", fontSize: 11, marginBottom: 8, textTransform: "uppercase", letterSpacing: 1 }}>{card.label}</div>
                  <div style={{ color: card.color, fontSize: 20, fontWeight: 700 }}>{card.value}</div>
                </div>
              ))}
            </div>

            {/* Treatment Recommendation */}
            <div style={{
              padding: "16px 20px",
              borderRadius: 10,
              marginBottom: 24,
              background: result.tpa_eligible ? "#0a2a0a" : "#2a0a0a",
              border: `1px solid ${result.tpa_eligible ? "#00ff8844" : "#ff444444"}`,
            }}>
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                {result.tpa_eligible ? "✅ Treatment Recommended" : "⚠️ Outside Treatment Window"}
              </div>
              <div style={{ color: "#aaa", fontSize: 13 }}>
                {result.tpa_eligible
                  ? `Patient is within the treatment window. Estimated stroke onset ${result.onset_hours_ago} hours ago. tPA or thrombectomy may be indicated.`
                  : `Stroke onset estimated at ${result.onset_hours_ago} hours ago. Patient may be outside the standard tPA window (4.5 hrs). Consult neurologist.`}
              </div>
            </div>

            {/* Heatmap */}
            {result.heatmap_base64 && (
              <div>
                <div style={{ color: "#555", fontSize: 12, marginBottom: 10, textTransform: "uppercase", letterSpacing: 1 }}>MRI Lesion Visualization</div>
                <img
                  src={`data:image/png;base64,${result.heatmap_base64}`}
                  alt="Lesion heatmap"
                  style={{ width: "100%", borderRadius: 10, border: "1px solid #222" }}
                />
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}