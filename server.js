import express from "express";
import multer from "multer";
import { spawn } from "child_process";
import path from "path";

const app = express();
const upload = multer({ dest: "uploads/" });

// OCR endpoint
app.post("/ocr", upload.single("image"), (req, res) => {
  if (!req.file) return res.status(400).json({ error: "No image uploaded" });

  const imagePath = path.resolve(req.file.path);
  const python = spawn("python", ["ocr.py", imagePath]);

  let data = "";
  python.stdout.on("data", (chunk) => {
    data += chunk.toString();
  });

  python.stderr.on("data", (err) => {
    console.error("Python error:", err.toString());
  });

  python.on("close", (code) => {
    try {
      const result = JSON.parse(data);
      res.json(result);
    } catch (e) {
      res.status(500).json({ error: "Failed to parse OCR output" });
    }
  });
});

app.listen(3000, () => {
  console.log("OCR API running on http://localhost:3000");
});
