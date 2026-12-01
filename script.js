import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { pipeline, env } from '@huggingface/transformers';

// Fetch models directly from Hugging Face Hub
env.allowLocalModels = false;

// DOM Elements
const canvasContainer = document.getElementById('canvasContainer');
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const sampleBtn = document.getElementById('sampleBtn');
const helpBtn = document.getElementById('helpBtn');
const welcomeModal = document.getElementById('welcomeModal');
const closeGuideBtn = document.getElementById('closeGuideBtn');
const startGuideBtn = document.getElementById('startGuideBtn');

const modelProgressBox = document.getElementById('modelProgressBox');
const progressBar = document.getElementById('progressBar');
const progressPercent = document.getElementById('progressPercent');
const depthPreviewBox = document.getElementById('depthPreviewBox');
const depthPreviewCanvas = document.getElementById('depthPreviewCanvas');
const backendBadge = document.getElementById('backendBadge');

const viewModeButtons = document.querySelectorAll('.seg-btn');
const themeButtons = document.querySelectorAll('.theme-btn');
const depthSlider = document.getElementById('depthSlider');
const depthValue = document.getElementById('depthValue');
const smoothSlider = document.getElementById('smoothSlider');
const smoothValue = document.getElementById('smoothValue');
const invertDepthToggle = document.getElementById('invertDepthToggle');
const autoRotateToggle = document.getElementById('autoRotateToggle');

const downloadGlbBtn = document.getElementById('downloadGlbBtn');
const downloadPngBtn = document.getElementById('downloadPngBtn');
const resetBtn = document.getElementById('resetBtn');

const loader = document.getElementById('loader');
const loaderText = document.getElementById('loaderText');
const errorOverlay = document.getElementById('errorOverlay');
const errorMessage = document.getElementById('errorMessage');
const retryBtn = document.getElementById('retryBtn');

// Three.js Scene & Camera Setup
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
    42,
    canvasContainer.clientWidth / canvasContainer.clientHeight,
    0.1,
    100
);
camera.position.set(0, 0, 3.1);

const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true // Required for clean PNG screenshot capture
});
renderer.setSize(canvasContainer.clientWidth, canvasContainer.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
canvasContainer.appendChild(renderer.domElement);

// Orbit Controls with Limited Angles & Slow Auto-Rotate
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.enablePan = false;
controls.minDistance = 1.6;
controls.maxDistance = 5.2;

controls.minAzimuthAngle = -Math.PI / 4;
controls.maxAzimuthAngle = Math.PI / 4;
controls.minPolarAngle = Math.PI / 2 - Math.PI / 5;
controls.maxPolarAngle = Math.PI / 2 + Math.PI / 5;

controls.autoRotate = true;
controls.autoRotateSpeed = 0.75;

controls.addEventListener('start', () => {
    controls.autoRotate = false;
    autoRotateToggle.checked = false;
});

// Soft Diffused Lighting
const hemiLight = new THREE.HemisphereLight(0xfff5f0, 0x3b1e4a, 1.45);
hemiLight.position.set(0, 4, 2);
scene.add(hemiLight);

const softKeyLight = new THREE.DirectionalLight(0xffdfc8, 0.95);
softKeyLight.position.set(2, 2.5, 4);
scene.add(softKeyLight);

const softFillLight = new THREE.DirectionalLight(0xff8ab4, 0.45);
softFillLight.position.set(-2.5, -1.5, 3);
scene.add(softFillLight);

// Application State
let activeObject = null;
let currentGeometry = null;
let currentColorTexture = null;
let currentDepthTexture = null;
let rawDepthCanvas = null;
let currentViewMode = 'solid';
let depthEstimator = null;
let activeBackend = 'webgpu';
let lastAttemptedSource = null;

// Smooth entrance scale animation state
let meshAnimScale = 1;

const MODEL_ID = 'onnx-community/depth-anything-v2-small';

/**
 * Welcome Guide Modal Handlers
 */
function openGuide() {
    welcomeModal.classList.remove('hidden');
}

function closeGuide() {
    welcomeModal.classList.add('hidden');
}

helpBtn.addEventListener('click', openGuide);
closeGuideBtn.addEventListener('click', closeGuide);
startGuideBtn.addEventListener('click', closeGuide);
welcomeModal.addEventListener('click', (e) => {
    if (e.target === welcomeModal) closeGuide();
});

/**
 * Background Theme Switcher (3 Themes: Sunset Plum, Midnight, Studio Light)
 */
const THEME_CONFIG = {
    plum: { sky: 0xfff5f0, ground: 0x3b1e4a },
    midnight: { sky: 0xe6f7ff, ground: 0x0f2547 },
    studio: { sky: 0xffffff, ground: 0xd8cedf }
};

themeButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
        themeButtons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const selected = btn.dataset.theme;
        document.body.dataset.theme = selected;

        const lights = THEME_CONFIG[selected] || THEME_CONFIG.plum;
        hemiLight.color.setHex(lights.sky);
        hemiLight.groundColor.setHex(lights.ground);
    });
});

/**
 * Friendly Error Display & Retry
 */
function showFriendlyError(msg) {
    loader.classList.add('hidden');
    errorMessage.textContent = msg;
    errorOverlay.classList.remove('hidden');
}

function hideFriendlyError() {
    errorOverlay.classList.add('hidden');
}

retryBtn.addEventListener('click', () => {
    hideFriendlyError();
    if (lastAttemptedSource) {
        loadImageSource(lastAttemptedSource.src, lastAttemptedSource.isSample);
    }
});

/**
 * Detects WebGPU support with automatic WASM fallback
 */
async function detectBestDevice() {
    if ('gpu' in navigator) {
        try {
            const adapter = await navigator.gpu.requestAdapter();
            if (adapter) return 'webgpu';
        } catch {
            // Fallback to WASM
        }
    }
    return 'wasm';
}

/**
 * Initializes the Transformers.js depth-estimation pipeline
 */
async function getDepthEstimator() {
    if (depthEstimator) return depthEstimator;

    const fileProgressMap = new Map();
    const updateProgress = (info) => {
        if (info.status === 'progress' && info.file) {
            modelProgressBox.classList.remove('hidden');
            fileProgressMap.set(info.file, info.progress || 0);
            const total = [...fileProgressMap.values()].reduce((a, b) => a + b, 0);
            const avg = Math.min(100, Math.round(total / fileProgressMap.size));
            progressBar.style.width = `${avg}%`;
            progressPercent.textContent = `${avg}%`;
        } else if (info.status === 'ready') {
            progressBar.style.width = '100%';
            progressPercent.textContent = '100%';
            setTimeout(() => modelProgressBox.classList.add('hidden'), 600);
        }
    };

    activeBackend = await detectBestDevice();

    try {
        depthEstimator = await pipeline('depth-estimation', MODEL_ID, {
            device: activeBackend,
            dtype: activeBackend === 'webgpu' ? 'fp16' : 'q8',
            progress_callback: updateProgress
        });
    } catch (err) {
        if (activeBackend === 'webgpu') {
            console.warn('WebGPU failed, falling back to WASM:', err);
            activeBackend = 'wasm';
            depthEstimator = await pipeline('depth-estimation', MODEL_ID, {
                device: 'wasm',
                dtype: 'q8',
                progress_callback: updateProgress
            });
        } else {
            throw err;
        }
    }

    backendBadge.textContent = activeBackend.toUpperCase();
    return depthEstimator;
}

/**
 * Downscales large photos so longest edge <= 512px before AI processing
 */
function downscaleImage(img, maxSide = 512) {
    const scale = Math.min(maxSide / img.width, maxSide / img.height, 1);
    const w = Math.round(img.width * scale);
    const h = Math.round(img.height * scale);

    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, w, h);
    return canvas;
}

/**
 * Converts Transformers.js RawImage depth map to an HTMLCanvasElement
 */
function rawImageToCanvas(rawDepth) {
    const canvas = document.createElement('canvas');
    canvas.width = rawDepth.width;
    canvas.height = rawDepth.height;
    const ctx = canvas.getContext('2d');
    const imageData = ctx.createImageData(rawDepth.width, rawDepth.height);
    const pixels = imageData.data;
    const data = rawDepth.data;
    const channels = rawDepth.channels || 1;

    for (let i = 0, j = 0; i < data.length; i += channels, j += 4) {
        const val = data[i];
        pixels[j] = val;
        pixels[j + 1] = val;
        pixels[j + 2] = val;
        pixels[j + 3] = 255;
    }

    ctx.putImageData(imageData, 0, 0);
    return canvas;
}

/**
 * Applies optional Gaussian smoothing and depth inversion
 */
function buildProcessedDepthCanvas(sourceCanvas, blurPx, invert) {
    const w = sourceCanvas.width;
    const h = sourceCanvas.height;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');

    if (blurPx > 0) {
        ctx.filter = `blur(${blurPx}px)`;
    }
    ctx.drawImage(sourceCanvas, 0, 0);
    ctx.filter = 'none';

    if (invert) {
        const imgData = ctx.getImageData(0, 0, w, h);
        const data = imgData.data;
        for (let i = 0; i < data.length; i += 4) {
            data[i] = 255 - data[i];
            data[i + 1] = 255 - data[i + 1];
            data[i + 2] = 255 - data[i + 2];
        }
        ctx.putImageData(imgData, 0, 0);
    }

    return canvas;
}

/**
 * Renders the small depth map preview in the sidebar
 */
function renderDepthPreview(depthCanvas) {
    depthPreviewBox.classList.remove('hidden');
    depthPreviewCanvas.width = depthCanvas.width;
    depthPreviewCanvas.height = depthCanvas.height;
    const ctx = depthPreviewCanvas.getContext('2d');
    ctx.drawImage(depthCanvas, 0, 0);
}

/**
 * Computes signed displacement scale
 */
function getEffectiveDisplacement() {
    const raw = Number(depthSlider.value);
    return invertDepthToggle.checked ? -raw : raw;
}

/**
 * Builds vertex-displaced BufferGeometry (used for Point Cloud & GLB export)
 */
function createBakedDisplacedGeometry(baseGeometry, depthCanvas) {
    const geo = baseGeometry.clone();
    const pos = geo.attributes.position;
    const uv = geo.attributes.uv;

    const ctx = depthCanvas.getContext('2d');
    const w = depthCanvas.width;
    const h = depthCanvas.height;
    const pixels = ctx.getImageData(0, 0, w, h).data;

    const scale = getEffectiveDisplacement();
    const bias = -scale * 0.5;

    for (let i = 0; i < pos.count; i++) {
        const u = Math.min(1, Math.max(0, uv.getX(i)));
        const v = Math.min(1, Math.max(0, 1 - uv.getY(i)));
        const px = Math.min(w - 1, Math.floor(u * (w - 1)));
        const py = Math.min(h - 1, Math.floor(v * (h - 1)));
        const lum = pixels[(py * w + px) * 4] / 255;
        pos.setZ(i, lum * scale + bias);
    }
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    return geo;
}

/**
 * Creates a colored Point Cloud object from geometry, photo texture, and depth canvas
 */
function createPointCloudObject(baseGeometry, colorTex, depthCanvas) {
    const geo = createBakedDisplacedGeometry(baseGeometry, depthCanvas);
    const pos = geo.attributes.position;
    const uv = geo.attributes.uv;
    const w = depthCanvas.width;
    const h = depthCanvas.height;

    const pointsMat = new THREE.PointsMaterial({
        size: 0.015,
        sizeAttenuation: true
    });

    if (colorTex.image) {
        const cCanvas = document.createElement('canvas');
        cCanvas.width = w;
        cCanvas.height = h;
        const cCtx = cCanvas.getContext('2d');
        cCtx.drawImage(colorTex.image, 0, 0, w, h);
        const cPixels = cCtx.getImageData(0, 0, w, h).data;

        const colors = new Float32Array(pos.count * 3);
        for (let i = 0; i < pos.count; i++) {
            const u = Math.min(1, Math.max(0, uv.getX(i)));
            const v = Math.min(1, Math.max(0, 1 - uv.getY(i)));
            const px = Math.min(w - 1, Math.floor(u * (w - 1)));
            const py = Math.min(h - 1, Math.floor(v * (h - 1)));
            const idx = (py * w + px) * 4;
            colors[i * 3] = Math.pow(cPixels[idx] / 255, 2.2);
            colors[i * 3 + 1] = Math.pow(cPixels[idx + 1] / 255, 2.2);
            colors[i * 3 + 2] = Math.pow(cPixels[idx + 2] / 255, 2.2);
        }
        geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        pointsMat.vertexColors = true;
    }

    return new THREE.Points(geo, pointsMat);
}

/**
 * Renders the active 3D object in Solid, Wireframe, or Point Cloud mode
 */
function rebuildSceneObject(animateEntrance = false) {
    if (!currentGeometry || !currentColorTexture) return;

    if (activeObject) {
        scene.remove(activeObject);
        if (activeObject.isPoints) {
            activeObject.geometry.dispose();
        }
        activeObject.material.dispose();
    }

    const strength = getEffectiveDisplacement();

    if (currentViewMode === 'points' && rawDepthCanvas) {
        const processedCanvas = buildProcessedDepthCanvas(
            rawDepthCanvas,
            Number(smoothSlider.value),
            false
        );
        activeObject = createPointCloudObject(
            currentGeometry,
            currentColorTexture,
            processedCanvas
        );
    } else {
        const material = new THREE.MeshStandardMaterial({
            map: currentColorTexture,
            displacementMap: currentDepthTexture,
            displacementScale: currentDepthTexture ? strength : 0,
            displacementBias: currentDepthTexture ? -strength * 0.5 : 0,
            roughness: 0.72,
            metalness: 0.02,
            wireframe: currentViewMode === 'wireframe',
            side: THREE.FrontSide
        });
        activeObject = new THREE.Mesh(currentGeometry, material);
    }

    if (animateEntrance) {
        meshAnimScale = 0.86;
        activeObject.scale.setScalar(meshAnimScale);
    }

    scene.add(activeObject);
}

/**
 * Builds geometry and textures from photo + AI depth map
 */
function buildDisplacedSurface(img, depthCanvas) {
    currentGeometry?.dispose();
    currentColorTexture?.dispose();
    currentDepthTexture?.dispose();

    const aspect = img.width / img.height;
    const planeWidth = aspect >= 1 ? 2.2 : 2.2 * aspect;
    const planeHeight = aspect >= 1 ? 2.2 / aspect : 2.2;

    const maxSegments = 260;
    const segX = Math.max(64, Math.round(maxSegments * (aspect >= 1 ? 1 : aspect)));
    const segY = Math.max(64, Math.round(maxSegments * (aspect >= 1 ? 1 / aspect : 1)));
    currentGeometry = new THREE.PlaneGeometry(planeWidth, planeHeight, segX, segY);

    currentColorTexture = new THREE.Texture(img);
    currentColorTexture.colorSpace = THREE.SRGBColorSpace;
    currentColorTexture.anisotropy = renderer.capabilities.getMaxAnisotropy();
    currentColorTexture.needsUpdate = true;

    currentDepthTexture = new THREE.CanvasTexture(depthCanvas);
    currentDepthTexture.minFilter = THREE.LinearFilter;
    currentDepthTexture.magFilter = THREE.LinearFilter;

    rebuildSceneObject(true);
}

/**
 * Runs AI depth estimation and generates the 3D surface
 */
async function processPhotoTo3D(img) {
    hideFriendlyError();
    loaderText.textContent = 'Loading AI Model...';
    loader.classList.remove('hidden');

    try {
        const estimator = await getDepthEstimator();

        loaderText.textContent = 'Estimating Depth with AI...';
        const scaledCanvas = downscaleImage(img, 512);
        const dataUrl = scaledCanvas.toDataURL('image/jpeg', 0.92);

        const output = await estimator(dataUrl);
        rawDepthCanvas = rawImageToCanvas(output.depth);

        const previewCanvas = buildProcessedDepthCanvas(
            rawDepthCanvas,
            Number(smoothSlider.value),
            invertDepthToggle.checked
        );
        renderDepthPreview(previewCanvas);

        const baseSmoothed = buildProcessedDepthCanvas(
            rawDepthCanvas,
            Number(smoothSlider.value),
            false
        );
        buildDisplacedSurface(img, baseSmoothed);
    } catch (error) {
        console.error('Depth estimation error:', error);
        showFriendlyError(
            'We could not generate the 3D depth map for this photo. Please check your connection for the first-time AI model download and try again.'
        );
    } finally {
        loader.classList.add('hidden');
    }
}

/**
 * Loads an image from a URL or DataURL and triggers AI 3D reconstruction
 */
function loadImageSource(src, isSample = false) {
    lastAttemptedSource = { src, isSample };
    hideFriendlyError();

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => processPhotoTo3D(img);
    img.onerror = () => {
        if (isSample) {
            showFriendlyError(
                'Could not find sample.jpg in the project folder. Make sure sample.jpg is next to index.html, or upload your own photo.'
            );
        } else {
            showFriendlyError(
                'That image could not be read. Please try a standard JPG, PNG, or WEBP photo.'
            );
        }
    };
    img.src = src;
}

/**
 * Handles uploaded File object
 */
function handleFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
        showFriendlyError('Please choose a valid image file (JPG, PNG, or WEBP).');
        return;
    }
    const reader = new FileReader();
    reader.onload = (e) => loadImageSource(e.target.result, false);
    reader.onerror = () =>
        showFriendlyError('Could not read the selected file from your device.');
    reader.readAsDataURL(file);
}

/**
 * Helper to trigger file download
 */
function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Download GLB (bakes displacement into real 3D geometry so external viewers see full 3D depth)
 */
downloadGlbBtn.addEventListener('click', () => {
    if (!currentGeometry || !currentColorTexture) return;

    const originalText = downloadGlbBtn.textContent;
    downloadGlbBtn.textContent = 'Exporting...';
    downloadGlbBtn.disabled = true;

    let exportGeo = currentGeometry.clone();
    if (rawDepthCanvas) {
        const processedDepth = buildProcessedDepthCanvas(
            rawDepthCanvas,
            Number(smoothSlider.value),
            false
        );
        exportGeo.dispose();
        exportGeo = createBakedDisplacedGeometry(currentGeometry, processedDepth);
    }

    const exportMat = new THREE.MeshStandardMaterial({
        map: currentColorTexture,
        roughness: 0.72,
        metalness: 0.02
    });
    const exportMesh = new THREE.Mesh(exportGeo, exportMat);
    exportMesh.name = 'PopUp3D_Mesh';

    const exporter = new GLTFExporter();
    exporter.parse(
        exportMesh,
        (glbBuffer) => {
            const blob = new Blob([glbBuffer], { type: 'model/gltf-binary' });
            triggerDownload(blob, 'popup3d-model.glb');
            exportGeo.dispose();
            exportMat.dispose();
            downloadGlbBtn.textContent = originalText;
            downloadGlbBtn.disabled = false;
        },
        (err) => {
            console.error('GLB Export Error:', err);
            exportGeo.dispose();
            exportMat.dispose();
            downloadGlbBtn.textContent = originalText;
            downloadGlbBtn.disabled = false;
            showFriendlyError('Could not export the 3D GLB file. Please try again.');
        },
        { binary: true }
    );
});

/**
 * Download PNG Snapshot of the current 3D viewport
 */
downloadPngBtn.addEventListener('click', () => {
    renderer.render(scene, camera);
    renderer.domElement.toBlob((blob) => {
        if (blob) {
            triggerDownload(blob, 'popup3d-snapshot.png');
        }
    }, 'image/png');
});

/**
 * Reset Button: restores sliders, toggles, view mode, and camera position
 */
resetBtn.addEventListener('click', () => {
    // Reset sliders & toggles
    depthSlider.value = '0.45';
    depthValue.textContent = '0.45';
    smoothSlider.value = '1';
    smoothValue.textContent = '1';
    invertDepthToggle.checked = false;
    autoRotateToggle.checked = true;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.75;

    // Reset View Mode to Solid
    currentViewMode = 'solid';
    viewModeButtons.forEach((b) => {
        b.classList.toggle('active', b.dataset.mode === 'solid');
    });

    // Rebuild depth map & 3D mesh with default parameters
    if (rawDepthCanvas) {
        const baseSmoothed = buildProcessedDepthCanvas(rawDepthCanvas, 1, false);
        renderDepthPreview(baseSmoothed);
        currentDepthTexture?.dispose();
        currentDepthTexture = new THREE.CanvasTexture(baseSmoothed);
        currentDepthTexture.minFilter = THREE.LinearFilter;
        currentDepthTexture.magFilter = THREE.LinearFilter;
    }
    rebuildSceneObject(true);

    // Reset Camera
    camera.position.set(0, 0, 3.1);
    controls.target.set(0, 0, 0);
    controls.update();
});

// Event Listeners: Upload & Drag-and-Drop
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
});

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});

// Sample Photo Button
sampleBtn.addEventListener('click', () => {
    loadImageSource('sample.jpg', true);
});

// View Mode Buttons (Solid, Wireframe, Point Cloud)
viewModeButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
        viewModeButtons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        currentViewMode = btn.dataset.mode;
        rebuildSceneObject(false);
    });
});

// Depth Strength Slider
depthSlider.addEventListener('input', (e) => {
    const val = Number(e.target.value);
    depthValue.textContent = val.toFixed(2);
    if (!activeObject) return;

    if (currentViewMode === 'points') {
        rebuildSceneObject(false);
    } else if (currentDepthTexture) {
        const signed = getEffectiveDisplacement();
        activeObject.material.displacementScale = signed;
        activeObject.material.displacementBias = -signed * 0.5;
    }
});

// Surface Smoothness Slider
smoothSlider.addEventListener('input', (e) => {
    smoothValue.textContent = e.target.value;
    if (!rawDepthCanvas) return;

    const previewCanvas = buildProcessedDepthCanvas(
        rawDepthCanvas,
        Number(e.target.value),
        invertDepthToggle.checked
    );
    renderDepthPreview(previewCanvas);

    const baseSmoothed = buildProcessedDepthCanvas(
        rawDepthCanvas,
        Number(e.target.value),
        false
    );
    currentDepthTexture?.dispose();
    currentDepthTexture = new THREE.CanvasTexture(baseSmoothed);
    currentDepthTexture.minFilter = THREE.LinearFilter;
    currentDepthTexture.magFilter = THREE.LinearFilter;

    rebuildSceneObject(false);
});

// Invert Depth Toggle
invertDepthToggle.addEventListener('change', () => {
    if (rawDepthCanvas) {
        const previewCanvas = buildProcessedDepthCanvas(
            rawDepthCanvas,
            Number(smoothSlider.value),
            invertDepthToggle.checked
        );
        renderDepthPreview(previewCanvas);
    }
    rebuildSceneObject(false);
});

// Slow Auto-Rotate Toggle
autoRotateToggle.addEventListener('change', (e) => {
    controls.autoRotate = e.target.checked;
});

// Responsive Resize
window.addEventListener('resize', () => {
    const width = canvasContainer.clientWidth;
    const height = canvasContainer.clientHeight;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
});

// Render Loop
function animate() {
    requestAnimationFrame(animate);

    // Smooth spring-in scale animation when a 3D photo loads or resets
    if (activeObject && meshAnimScale < 1) {
        meshAnimScale += (1 - meshAnimScale) * 0.12;
        if (1 - meshAnimScale < 0.002) meshAnimScale = 1;
        activeObject.scale.setScalar(meshAnimScale);
    }

    if (controls.autoRotate) {
        const azimuth = controls.getAzimuthalAngle();
        if (azimuth >= controls.maxAzimuthAngle - 0.02) {
            controls.autoRotateSpeed = -Math.abs(controls.autoRotateSpeed);
        } else if (azimuth <= controls.minAzimuthAngle + 0.02) {
            controls.autoRotateSpeed = Math.abs(controls.autoRotateSpeed);
        }
    }

    controls.update();
    renderer.render(scene, camera);
}

// Initial Placeholder Plane before any photo is uploaded
function initWelcomePlane() {
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 640;
    tempCanvas.height = 420;
    const ctx = tempCanvas.getContext('2d');

    const grad = ctx.createLinearGradient(0, 0, 640, 420);
    grad.addColorStop(0, '#ff7e29');
    grad.addColorStop(1, '#ff3d7f');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 640, 420);

    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 44px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('PopUp3D', 320, 195);
    ctx.font = '20px sans-serif';
    ctx.fillText('Upload a photo or click "Try sample photo"', 320, 238);

    currentColorTexture = new THREE.CanvasTexture(tempCanvas);
    currentColorTexture.colorSpace = THREE.SRGBColorSpace;
    currentGeometry = new THREE.PlaneGeometry(2.2, 2.2 * (420 / 640), 96, 64);

    rebuildSceneObject(true);
}

initWelcomePlane();
animate();