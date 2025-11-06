import "./style.css";
import { SelectionManager } from "./ui-utils.js";
import { EvaluationManager } from "./evaluation-manager.js";

export interface Point {
  x: number;
  y: number;
}

export interface DetectedShape {
  type: "circle" | "triangle" | "rectangle" | "pentagon" | "star";
  confidence: number;
  boundingBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  center: Point;
  area: number;
}

export interface DetectionResult {
  shapes: DetectedShape[];
  processingTime: number;
  imageWidth: number;
  imageHeight: number;
}

export class ShapeDetector {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /**
   * MAIN ALGORITHM TO IMPLEMENT
   * Method for detecting shapes in an image
   * @param imageData - ImageData from canvas
   * @returns Promise<DetectionResult> - Detection results
   */
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const startTime = performance.now();
    const { width, height, data } = imageData;

    // 1. Binarize the image (grayscale + threshold)
    // We get a 1D array where 1 = shape, 0 = background
    const binaryImage = this.binarize(data, width, height);

    // 2. Find all contours
    const contours = this.findContours(binaryImage, width, height);

    const detectedShapes: DetectedShape[] = [];

    // 3. Analyze each contour
    for (const contour of contours) {
      // Filter out small "noise" contours
      if (contour.length < 50) {
        continue;
      }

      // 4. Analyze and classify the contour
      const shape = this.analyzeContour(contour);

      if (shape) {
        detectedShapes.push(shape);
      }
    }

    const processingTime = performance.now() - startTime;
    return {
      shapes: detectedShapes,
      processingTime: processingTime,
      imageWidth: width,
      imageHeight: height,
    };
  }

  //Step 1: Binarize Image
  //Converts RGBA image data to a simple 1D binary array (1=shape, 0=background)

  private binarize(
    data: Uint8ClampedArray,
    width: number,
    height: number
  ): Uint8Array {
    const binary = new Uint8Array(width * height);
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const a = data[i + 3];

      // Use luminance for grayscale
      const gray = 0.299 * r + 0.587 * g + 0.114 * b;

      // Threshold: Assume shapes are dark (gray < 128) and visible (alpha > 50)
      const index = i / 4;
      binary[index] = gray < 128 && a > 50 ? 1 : 0;
    }
    return binary;
  }

  
  //Step 2: Find Contours
  //Finds all connected components (blobs) and traces their perimeters.

  private findContours(
    binaryImage: Uint8Array,
    width: number,
    height: number
  ): Point[][] {
    const contours: Point[][] = [];
    // Keep track of visited pixels to avoid processing them more than once
    const visited = new Uint8Array(width * height);
    const get = (x: number, y: number) => {
      if (x < 0 || x >= width || y < 0 || y >= height) return 0;
      return binaryImage[y * width + x];
    };

    // 8-way neighbor offsets (N, NE, E, SE, S, SW, W, NW)
    const neighbors = [
      { x: 0, y: -1 }, { x: 1, y: -1 }, { x: 1, y: 0 }, { x: 1, y: 1 },
      { x: 0, y: 1 }, { x: -1, y: 1 }, { x: -1, y: 0 }, { x: -1, y: -1 }
    ];

    // Traces the perimeter of a blob starting from a single point
    const trace = (startX: number, startY: number): Point[] => {
      const contour: Point[] = [];
      let x = startX;
      let y = startY;
      let dir = 0; // Start by looking East

      do {
        contour.push({ x, y });
        // Mark contour pixel as visited (with label 2)
        visited[y * width + x] = 2;

        // Find the next contour pixel
        let nextDir = -1;
        for (let i = 0; i < 8; i++) {
          // Turn clockwise from the direction *after* where we came from
          const currentDir = (dir + 6 + i) % 8; 
          const newX = x + neighbors[currentDir].x;
          const newY = y + neighbors[currentDir].y;

          if (get(newX, newY) === 1) {
            x = newX;
            y = newY;
            dir = currentDir;
            nextDir = currentDir;
            break;
          }
        }
        if (nextDir === -1) {
          break; // Isolated pixel
        }
      } while (x !== startX || y !== startY);

      return contour;
    };
    
    // Flood-fill (BFS) to mark all pixels in a blob as visited
    const floodFill = (startX: number, startY: number) => {
      const stack: Point[] = [{ x: startX, y: startY }];
      while(stack.length > 0) {
        const {x, y} = stack.pop()!;
        const index = y * width + x;
        if (x < 0 || x >= width || y < 0 || y >= height || visited[index] || binaryImage[index] === 0) {
          continue;
        }
        visited[index] = 1; // Mark as visited (label 1)
        stack.push({x: x+1, y});
        stack.push({x: x-1, y});
        stack.push({x: x, y: y+1});
        stack.push({x: x, y: y-1});
      }
    };

    // Main loop to find all blobs
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const index = y * width + x;
        if (binaryImage[index] === 1 && visited[index] === 0) {
          // Found the start of a new, unvisited shape
          const contour = trace(x, y);
          contours.push(contour);
          // Fill the *inside* of the shape so we don't detect inner holes
          // or re-process these pixels
          floodFill(x, y);
        }
      }
    }
    return contours;
  }

  //Step 3 & 4: Analyze and Classify a single contour
  
  private analyzeContour(contour: Point[]): DetectedShape | null {
    // 3. Calculate Properties 
    const { area, boundingBox, center } = this.calculateProperties(contour);
    const perimeter = this.calculatePerimeter(contour);

    if (area < 100 || perimeter === 0) {
      return null; // Filter out noise
    }

    // 4. Classification Logic 

    // Classifier 1: Circle

    const circularity = (4 * Math.PI * area) / (perimeter * perimeter);
    
    if (circularity > 0.88) {
      return {
        type: "circle",
        confidence: Math.min(0.99, circularity),
        boundingBox: boundingBox,
        center: center,
        area: area,
      };
    }

    // Classifier 2: Polygons (Triangle, Rectangle, Pentagon, Star)
    // We simplify the contour into a set of vertices using Ramer-Douglas-Peucker
    const epsilon = 0.02 * perimeter; // Epsilon based on perimeter
    const vertices = this.simplifyRDP(contour, epsilon);
    let n = vertices.length;

    // RDP may leave the closing point, remove it if it's same as start
    const p1 = vertices[0];
    const pEnd = vertices[n-1];
    if (p1.x === pEnd.x && p1.y === pEnd.y && n > 1) {
      n--;
    }

    // Classify based on vertex count
    switch (n) {
      case 3:
        return {
          type: "triangle",
          confidence: 0.95,
          boundingBox,
          center,
          area: this.calculateShoelaceArea(vertices), // Use polygon area
        };
      case 4:
        // Check for rectangle-like properties (e.g., angles)
        const confidence = this.checkRectangleNess(vertices, boundingBox);
        if (confidence > 0.7) {
          return {
            type: "rectangle",
            confidence: confidence,
            boundingBox,
            center,
            area: this.calculateShoelaceArea(vertices),
          };
        }
        break;
      case 5:
        return {
          type: "pentagon",
          confidence: 0.9,
          boundingBox,
          center,
          area: this.calculateShoelaceArea(vertices),
        };
      case 10:
        // A 5-pointed star is often simplified to 10 vertices (5 points, 5 valleys)
        const starConfidence = this.checkIsStar(vertices, center);
        if (starConfidence > 0.7) {
          return {
            type: "star",
            confidence: starConfidence,
            boundingBox,
            center,
            area: this.calculateShoelaceArea(vertices),
          };
        }
        break;
    }

    return null; // Unrecognized shape
  }

  
  //Calculates basic properties (Area, Bounding Box, Center) from a contour
  
  private calculateProperties(contour: Point[]): {
    area: number;
    boundingBox: { x: number; y: number; width: number; height: number };
    center: Point;
  } {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    let sumX = 0;
    let sumY = 0;
    
    let area = 0;
    for (let i = 0; i < contour.length; i++) {
      const p1 = contour[i];
      const p2 = contour[(i + 1) % contour.length];
      
      sumX += p1.x;
      sumY += p1.y;
      if (p1.x < minX) minX = p1.x;
      if (p1.y < minY) minY = p1.y;
      if (p1.x > maxX) maxX = p1.x;
      if (p1.y > maxY) maxY = p1.y;

      area += (p1.x * p2.y - p2.x * p1.y);
    }
    
    const finalArea = Math.abs(area / 2);
    const boundingBox = { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
    
    // Use Bounding Box center as the center point (simple and fast)
    const center = {
        x: boundingBox.x + boundingBox.width / 2,
        y: boundingBox.y + boundingBox.height / 2
    };

    return { area: finalArea, boundingBox, center };
  }
  
  //Calculates polygon area from vertices using Shoelace formula 

  private calculateShoelaceArea(vertices: Point[]): number {
      let area = 0;
      for (let i = 0; i < vertices.length; i++) {
          const p1 = vertices[i];
          const p2 = vertices[(i + 1) % vertices.length];
          area += (p1.x * p2.y - p2.x * p1.y);
      }
      return Math.abs(area / 2);
  }

  //Calculates the perimeter (length) of a contour
  private calculatePerimeter(contour: Point[]): number {
    let perimeter = 0;
    for (let i = 0; i < contour.length; i++) {
      const p1 = contour[i];
      const p2 = contour[(i + 1) % contour.length];
      perimeter += this.distance(p1, p2);
    }
    return perimeter;
  }
  
  // Standard distance formula 

  private distance(p1: Point, p2: Point): number {
    return Math.sqrt(Math.pow(p1.x - p2.x, 2) + Math.pow(p1.y - p2.y, 2));
  }
  
  // POLYGON SIMPLIFICATION (Ramer-Douglas-Peucker)

  
  private simplifyRDP(points: Point[], epsilon: number): Point[] {
    if (points.length < 2) {
      return points;
    }
    // Find the point with the maximum distance
    let dmax = 0;
    let index = 0;
    const end = points.length - 1;

    for (let i = 1; i < end; i++) {
      const d = this.perpendicularDistance(points[i], points[0], points[end]);
      if (d > dmax) {
        index = i;
        dmax = d;
      }
    }

    // If max distance is greater than epsilon, recursively simplify
    if (dmax > epsilon) {
      const recResults1 = this.simplifyRDP(points.slice(0, index + 1), epsilon);
      const recResults2 = this.simplifyRDP(points.slice(index, end + 1), epsilon);
      
      return recResults1.slice(0, -1).concat(recResults2);
    } else {
      return [points[0], points[end]];
    }
  }

  // Finds the perpendicular distance from a point to a line segment 
  private perpendicularDistance(p: Point, p1: Point, p2: Point): number {
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const mag = Math.sqrt(dx * dx + dy * dy);
    
    if (mag === 0) {
      return this.distance(p, p1);
    }
    
    return Math.abs(dy * p.x - dx * p.y + p2.x * p1.y - p2.y * p1.x) / mag;
  }
  
  // CLASSIFICATION HEURISTICS
  
  // Checks if 4 vertices form a "good" rectangle 
  private checkRectangleNess(vertices: Point[], bbox: any): number {
    if (vertices.length !== 4) return 0;
    const polyArea = this.calculateShoelaceArea(vertices);
    const bboxArea = bbox.width * bbox.height;
    const areaRatio = bboxArea > 0 ? polyArea / bboxArea : 0;
    let rightAngles = 0;
    for(let i=0; i < 4; i++) {
      const p1 = vertices[(i + 3) % 4]; 
      const p2 = vertices[i];          
      const p3 = vertices[(i + 1) % 4]; 
      
      const v1 = { x: p1.x - p2.x, y: p1.y - p2.y };
      const v2 = { x: p3.x - p2.x, y: p3.y - p2.y };
      const mag1 = Math.sqrt(v1.x*v1.x + v1.y*v1.y);
      const mag2 = Math.sqrt(v2.x*v2.x + v2.y*v2.y);
      
      if (mag1 > 0 && mag2 > 0) {
        const dot = v1.x * v2.x + v1.y * v2.y;
        const cosTheta = dot / (mag1 * mag2);
        // Check if angle is within ~20 degrees of 90 (cos(90) = 0)
        if (Math.abs(cosTheta) < 0.34) { // cos(70 deg) approx 0.34
            rightAngles++;
        }
      }
    }
    
    // Confidence is a blend of these heuristics
    let confidence = 0.5 + (rightAngles * 0.1) + (areaRatio * 0.1);
    return Math.min(0.95, confidence);
  }
  

  // Checks if 10 vertices form a "good" 5-pointed star and calculates confidence 
  private checkIsStar(vertices: Point[], center: Point): number {
    if (vertices.length !== 10) return 0;

    const distances = vertices.map(v => this.distance(v, center));
    
    // Find clusters of "outer" (long) and "inner" (short) points
    const sortedDist = [...distances].sort((a, b) => a - b);
    const innerMedian = sortedDist[2]; // Median of 5 shortest
    const outerMedian = sortedDist[7]; // Median of 5 longest
    
    // Metric 1: Ratio of outer to inner points.
    // If they are not distinct, it's not a star.
    const ratio = innerMedian > 0 ? outerMedian / innerMedian : 0;
    if (ratio < 1.5) { // Hard threshold: if outer points aren't 50% longer, reject
      return 0;
    }
    
    // Base confidence on the ratio. We'll say a ratio of 3.0 or more is "perfect" (1.0).
    // This maps the range [1.5, 3.0] to [0.0, 1.0].
    const ratioConfidence = Math.min(1.0, (ratio - 1.5) / 1.5);

    // Metric 2: Cluster tightness.
    // Check if we actually have 5 points in each cluster.
    let outerPoints: number[] = [];
    let innerPoints: number[] = [];
    
    distances.forEach(d => {
      // Use a relative tolerance for clustering
      if (Math.abs(d - outerMedian) < outerMedian * 0.3) {
        outerPoints.push(d);
      } else if (Math.abs(d - innerMedian) < innerMedian * 0.3) {
        innerPoints.push(d);
      }
    });

    // We must have 5 of each. If not, it's a malformed shape.
    if (outerPoints.length !== 5 || innerPoints.length !== 5) {
      return 0; // Not a 5-pointed star, reject
    }
    
    // Metric 3: Variance within clusters.
    const outerRange = Math.max(...outerPoints) - Math.min(...outerPoints);
    const innerRange = Math.max(...innerPoints) - Math.min(...innerPoints);
    
    const outerVariation = outerMedian > 0 ? outerRange / outerMedian : 0;
    const innerVariation = innerMedian > 0 ? innerRange / innerMedian : 0;
    
    // Confidence drops as variation increases. We'll allow up to 40% variation
    // before confidence for this metric drops to 0.
    const outerConfidence = Math.max(0, 1 - outerVariation / 0.4);
    const innerConfidence = Math.max(0, 1 - innerVariation / 0.4);

    // Final score is a weighted average of these metrics
    // Cluster tightness/regularity is also important (25% each)
    const finalConfidence = 0.5 * ratioConfidence + 0.25 * outerConfidence + 0.25 * innerConfidence;
    return finalConfidence > 0.5 ? Math.min(finalConfidence, 0.99) : 0;
  }

  async loadImage(file: File): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        this.canvas.width = img.width;
        this.canvas.height = img.height;
        this.ctx.drawImage(img, 0, 0);
        const imageData = this.ctx.getImageData(
          0,
          0,
          this.canvas.width,
          this.canvas.height
        );
        URL.revokeObjectURL(url);
        resolve(imageData);
      };
      img.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(err);
      };
      img.src = url;
    });
  }

  drawResults(
    imageData: ImageData,
    results: DetectionResult,
    showBoundingBox: boolean,
    showCenter: boolean,
    showLabel: boolean
  ) {
    this.canvas.width = imageData.width;
    this.canvas.height = imageData.height;
    this.ctx.putImageData(imageData, 0, 0);

    this.ctx.font = "14px Arial";
    this.ctx.lineWidth = 2;

    for (const shape of results.shapes) {
      const color = this.getColorForShape(shape.type);
      this.ctx.strokeStyle = color;
      this.ctx.fillStyle = color;

      // Draw Bounding Box
      if (showBoundingBox) {
        this.ctx.strokeRect(
          shape.boundingBox.x,
          shape.boundingBox.y,
          shape.boundingBox.width,
          shape.boundingBox.height
        );
      }

      // Draw Center Point
      if (showCenter) {
        this.ctx.beginPath();
        this.ctx.arc(shape.center.x, shape.center.y, 3, 0, 2 * Math.PI);
        this.ctx.fill();
      }

      // Draw Label
      if (showLabel) {
        const label = `${shape.type} (${(shape.confidence * 100).toFixed(0)}%)`;
        this.ctx.fillStyle = "white";
        const textMetrics = this.ctx.measureText(label);
        this.ctx.fillRect(
          shape.boundingBox.x,
          shape.boundingBox.y - 18,
          textMetrics.width + 4,
          18
        );
        this.ctx.fillStyle = color;
        this.ctx.fillText(label, shape.boundingBox.x + 2, shape.boundingBox.y - 4);
      }
    }
  }

  private getColorForShape(type: string): string {
    switch (type) {
      case "circle":    return "#E91E63"; // Pink
      case "rectangle": return "#2196F3"; // Blue
      case "triangle":  return "#4CAF50"; // Green
      case "pentagon":  return "#FF9800"; // Orange
      case "star":      return "#9C27B0"; // Purple
      default:          return "#FFFFFF";
    }
  }
}


class ShapeDetectionApp {
  private detector: ShapeDetector;
  private imageInput: HTMLInputElement;
  private resultsDiv: HTMLDivElement;
  private testImagesDiv: HTMLDivElement;
  private evaluateButton: HTMLButtonElement;
  private evaluationResultsDiv: HTMLDivElement;
  private selectionManager: SelectionManager;
  private evaluationManager: EvaluationManager;

  constructor() {
    const canvas = document.getElementById(
      "originalCanvas"
    ) as HTMLCanvasElement;
    this.detector = new ShapeDetector(canvas);

    this.imageInput = document.getElementById("imageInput") as HTMLInputElement;
    this.resultsDiv = document.getElementById("results") as HTMLDivElement;
    this.testImagesDiv = document.getElementById(
      "testImages"
    ) as HTMLDivElement;
    this.evaluateButton = document.getElementById(
      "evaluateButton"
    ) as HTMLButtonElement;
    this.evaluationResultsDiv = document.getElementById(
      "evaluationResults"
    ) as HTMLDivElement;

    this.selectionManager = new SelectionManager();
    this.evaluationManager = new EvaluationManager(
      this.detector,
      this.evaluateButton,
      this.evaluationResultsDiv
    );

    this.setupEventListeners();
    this.loadTestImages().catch(console.error);
  }

  private setupEventListeners(): void {
    this.imageInput.addEventListener("change", async (event) => {
      const file = (event.target as HTMLInputElement).files?.[0];
      if (file) {
        await this.processImage(file);
      }
    });

    this.evaluateButton.addEventListener("click", async () => {
      const selectedImages = this.selectionManager.getSelectedImages();
      await this.evaluationManager.runSelectedEvaluation(selectedImages);
    });
  }

  private async processImage(file: File): Promise<void> {
    try {
      this.resultsDiv.innerHTML = "<p>Processing...</p>";

      const imageData = await this.detector.loadImage(file);
      const results = await this.detector.detectShapes(imageData);

      this.displayResults(results);
    } catch (error) {
      this.resultsDiv.innerHTML = `<p>Error: ${error}</p>`;
    }
  }

  private displayResults(results: DetectionResult): void {
    const { shapes, processingTime } = results;

    let html = `
      <p><strong>Processing Time:</strong> ${processingTime.toFixed(2)}ms</p>
      <p><strong>Shapes Found:</strong> ${shapes.length}</p>
    `;

    if (shapes.length > 0) {
      html += "<h4>Detected Shapes:</h4><ul>";
      shapes.forEach((shape) => {
        html += `
          <li>
            <strong>${
              shape.type.charAt(0).toUpperCase() + shape.type.slice(1)
            }</strong><br>
            Confidence: ${(shape.confidence * 100).toFixed(1)}%<br>
            Center: (${shape.center.x.toFixed(1)}, ${shape.center.y.toFixed(
          1
        )})<br>
            Area: ${shape.area.toFixed(1)}px²
          </li>
        `;
      });
      html += "</ul>";
    } else {
      html +=
        "<p>No shapes detected. Please implement the detection algorithm.</p>";
    }

    this.resultsDiv.innerHTML = html;
  }

  private async loadTestImages(): Promise<void> {
    try {
      const module = await import("./test-images-data.js");
      const testImages = module.testImages;
      const imageNames = module.getAllTestImageNames();

      let html =
        '<h4>Click to upload your own image or use test images for detection. Right-click test images to select/deselect for evaluation:</h4><div class="evaluation-controls"><button id="selectAllBtn">Select All</button><button id="deselectAllBtn">Deselect All</button><span class="selection-info">0 images selected</span></div><div class="test-images-grid">';

      // Add upload functionality as first grid item
      html += `
        <div class="test-image-item upload-item" onclick="triggerFileUpload()">
          <div class="upload-icon">📁</div>
          <div class="upload-text">Upload Image</div>
          <div class="upload-subtext">Click to select file</div>
        </div>
      `;

      imageNames.forEach((imageName) => {
        const dataUrl = testImages[imageName as keyof typeof testImages];
        const displayName = imageName
          .replace(/[_-]/g, " ")
          .replace(/\.(svg|png)$/i, "");
        html += `
          <div class="test-image-item" data-image="${imageName}" 
               onclick="loadTestImage('${imageName}', '${dataUrl}')" 
               oncontextmenu="toggleImageSelection(event, '${imageName}')">
            <img src="${dataUrl}" alt="${imageName}">
            <div>${displayName}</div>
          </div>
        `;
      });

      html += "</div>";
      this.testImagesDiv.innerHTML = html;

      this.selectionManager.setupSelectionControls();

      (window as any).loadTestImage = async (name: string, dataUrl: string) => {
        try {
          const response = await fetch(dataUrl);
          const blob = await response.blob();
          const file = new File([blob], name, { type: "image/svg+xml" });

          const imageData = await this.detector.loadImage(file);
          const results = await this.detector.detectShapes(imageData);
          this.displayResults(results);

          console.log(`Loaded test image: ${name}`);
        } catch (error) {
          console.error("Error loading test image:", error);
        }
      };

      (window as any).toggleImageSelection = (
        event: MouseEvent,
        imageName: string
      ) => {
        event.preventDefault();
        this.selectionManager.toggleImageSelection(imageName);
      };

      // Add upload functionality
      (window as any).triggerFileUpload = () => {
        this.imageInput.click();
      };
    } catch (error) {
      this.testImagesDiv.innerHTML = `
        <p>Test images not available. Run 'node convert-svg-to-png.js' to generate test image data.</p>
        <p>SVG files are available in the test-images/ directory.</p>
      `;
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  new ShapeDetectionApp();
});
