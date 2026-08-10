/**
 * DeepScan AI — Node.js + Express Backend
 * Receives video upload → calls Python detector → returns JSON result
 */

const express    = require('express');
const multer     = require('multer');
const cors       = require('cors');
const { spawn }  = require('child_process');
const path       = require('path');
const fs         = require('fs');
const os         = require('os');

const app  = express();
const PORT = process.env.PORT || 3001;

// ── CORS ──────────────────────────────────────────────────────────────────────
app.use(cors({
  origin: '*',
  methods: ['GET', 'POST', 'OPTIONS', 'HEAD'],
  allowedHeaders: ['Content-Type', 'Authorization', 'X-Requested-With'],
  credentials: false,
  preflightContinue: false,
  optionsSuccessStatus: 204
}));

app.use(express.json());

// ── Multer — file upload to temp dir ─────────────────────────────────────────
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    const tmpDir = path.join(__dirname, 'temp_uploads');
    if (!fs.existsSync(tmpDir)) fs.mkdirSync(tmpDir, { recursive: true });
    cb(null, tmpDir);
  },
  filename: (req, file, cb) => {
    const ext  = path.extname(file.originalname) || '.mp4';
    const name = `upload_${Date.now()}${ext}`;
    cb(null, name);
  },
});

const ALLOWED_MIMES = [
  'video/mp4', 'video/quicktime', 'video/x-msvideo',
  'video/webm', 'video/x-matroska', 'video/mpeg',
];

const upload = multer({
  storage,
  limits: { fileSize: 100 * 1024 * 1024 }, // 100 MB
  fileFilter: (req, file, cb) => {
    const ext      = path.extname(file.originalname).toLowerCase();
    const validExts = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.mpeg', '.mpg'];
    const valid    = ALLOWED_MIMES.includes(file.mimetype) || validExts.includes(ext);
    cb(valid ? null : new Error(`Unsupported file type: ${file.mimetype}`), valid);
  },
});

// ── Routes ────────────────────────────────────────────────────────────────────
// Handle preflight requests
app.options('*', cors());

app.get('/', (req, res) => {
  res.json({
    name:    'DeepScan AI',
    version: '9.0.0',
    stack:   'Node.js + Express + Python CV/ML',
    status:  'running',
    endpoints: {
      health:  '/health',
      predict: 'POST /api/predict/',
      docs:    'N/A',
    },
  });
});

app.get('/health', (req, res) => {
  res.json({
    status:  'healthy',
    version: '9.0.0',
    runtime: `Node.js ${process.version}`,
  });
});

app.post('/api/predict/', upload.single('upload_video_file'), async (req, res) => {
  // Add CORS headers explicitly
  res.header('Access-Control-Allow-Origin', '*');
  res.header('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.header('Access-Control-Allow-Headers', 'Content-Type');
  
  if (!req.file) {
    return res.status(400).json({ detail: 'No video file uploaded.' });
  }

  const videoPath = req.file.path;
  const numFrames = parseInt(req.body.num_frames) || 30;
  // Clamp between 10 and 60
  const frames = Math.min(60, Math.max(10, numFrames));
  console.log(`\n[RECEIVED] ${req.file.originalname} (${(req.file.size / 1024 / 1024).toFixed(1)} MB) | frames: ${frames}`);

  try {
    const result = await runPythonDetector(videoPath, frames);
    res.json(result);
  } catch (err) {
    console.error('Detection error:', err);
    res.status(500).json({ detail: `Analysis failed: ${err.message}` });
  } finally {
    // Cleanup temp file
    fs.unlink(videoPath, () => {});
  }
});

// ── Python detector runner ────────────────────────────────────────────────────
function getPythonCmd() {
  // On Windows, use the venv Python directly so all packages are available
  if (process.platform === 'win32') {
    const venvPython = path.join(__dirname, '..', 'backend', 'venv', 'Scripts', 'python.exe');
    if (fs.existsSync(venvPython)) {
      console.log(`  [PYTHON] Using venv: ${venvPython}`);
      return venvPython;
    }
    return 'python'; // fallback
  }

  // On Linux/Mac, use venv python3 if available
  const venvPython = path.join(__dirname, '..', 'backend', 'venv', 'bin', 'python3');
  if (fs.existsSync(venvPython)) {
    console.log(`  [PYTHON] Using venv: ${venvPython}`);
    return venvPython;
  }

  // Railway/nixpacks fallback
  if (process.env.NIXPACKS_PYTHON_VERSION) return 'python3';

  return 'python3';
}

const PYTHON_CMD = getPythonCmd();
console.log(`  [PYTHON] Using command: ${PYTHON_CMD}`);

function runPythonDetector(videoPath, numFrames) {
  return new Promise((resolve, reject) => {
    // Path to detector script (in ../backend/)
    const detectorScript = path.join(__dirname, '..', 'backend', 'run_detector.py');
    
    // Debug: Check if backend folder and script exist
    const backendDir = path.join(__dirname, '..', 'backend');
    console.log(`  [DEBUG] Backend dir exists: ${fs.existsSync(backendDir)}`);
    console.log(`  [DEBUG] Detector script exists: ${fs.existsSync(detectorScript)}`);
    console.log(`  [DEBUG] Current dir: ${__dirname}`);
    console.log(`  [DEBUG] Script path: ${detectorScript}`);

    console.log(`  [PYTHON] Running: ${PYTHON_CMD} ${detectorScript} "${videoPath}" ${numFrames}`);

    const py = spawn(PYTHON_CMD, [detectorScript, videoPath, String(numFrames)], {
      cwd: path.join(__dirname, '..', 'backend'),
    });

    let stdout = '';
    let stderr = '';

    py.stdout.on('data', (data) => { stdout += data.toString(); });
    py.stderr.on('data', (data) => {
      stderr += data.toString();
      // Print Python logs to Node console
      process.stdout.write(data.toString());
    });

    py.on('close', (code) => {
      if (code !== 0) {
        console.error('Python stderr:', stderr);
        return reject(new Error(stderr.trim() || `Python exited with code ${code}`));
      }
      try {
        // Last line of stdout is the JSON result
        const lines      = stdout.trim().split('\n');
        const jsonLine   = lines[lines.length - 1];
        const result     = JSON.parse(jsonLine);
        resolve(result);
      } catch (e) {
        reject(new Error(`Failed to parse Python output: ${stdout}`));
      }
    });

    py.on('error', (err) => {
      reject(new Error(`Could not start Python: ${err.message}`));
    });
  });
}

// ── Error handler ─────────────────────────────────────────────────────────────
app.use((err, req, res, next) => {
  if (err.code === 'LIMIT_FILE_SIZE') {
    return res.status(413).json({ detail: 'File exceeds 100 MB limit.' });
  }
  res.status(400).json({ detail: err.message });
});

// ── Start ─────────────────────────────────────────────────────────────────────
app.listen(PORT, '0.0.0.0', () => {
  console.log('\n' + '='.repeat(55));
  console.log('  DeepScan AI -- Node.js + Express Backend v9.0');
  console.log(`  http://0.0.0.0:${PORT}`);
  console.log('='.repeat(55) + '\n');

  // Debug: Check if backend folder exists
  const backendDir = path.join(__dirname, '..', 'backend');
  const detectorScript = path.join(backendDir, 'run_detector.py');
  console.log(`  [STARTUP] Backend folder exists: ${fs.existsSync(backendDir)}`);
  console.log(`  [STARTUP] Detector script exists: ${fs.existsSync(detectorScript)}`);
  console.log(`  [STARTUP] __dirname: ${__dirname}`);
  console.log(`  [STARTUP] Ultra-lightweight mode: No PyTorch, pure OpenCV`);
  
  if (!fs.existsSync(backendDir)) {
    console.error('  [ERROR] Backend folder not found! Railway Root Directory must be set to "/" not "/node-backend"');
  }
});
