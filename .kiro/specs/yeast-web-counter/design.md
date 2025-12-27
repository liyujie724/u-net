# Design Document

## Overview

The Yeast-Web-Counter is a web-based application built with Streamlit that provides automated yeast cell counting and density calculation from microscopy images. The system uses a U-Net deep learning model for cell segmentation, OpenCV for image processing, and implements the watershed algorithm for separating touching cells. The application follows a simple pipeline architecture: image upload → parameter configuration → segmentation → post-processing → visualization and calculation.

## Architecture

The system follows a layered architecture with clear separation of concerns:

```
┌─────────────────────────────────────────┐
│         Streamlit Web Interface         │
│  (File Upload, Parameters, Display)     │
└─────────────────┬───────────────────────┘
                  │
┌─────────────────▼───────────────────────┐
│        Application Controller           │
│   (Orchestrates analysis pipeline)      │
└─────────────────┬───────────────────────┘
                  │
        ┌─────────┴─────────┐
        │                   │
┌───────▼────────┐  ┌──────▼──────────┐
│  Segmentation  │  │   Calculation   │
│     Module     │  │     Module      │
│  (U-Net Model) │  │  (Density Calc) │
└───────┬────────┘  └──────┬──────────┘
        │                   │
┌───────▼────────┐  ┌──────▼──────────┐
│ Post-Processing│  │  Visualization  │
│   (Watershed)  │  │     Module      │
└────────────────┘  └─────────────────┘
```

**Key Architectural Decisions:**

1. **Streamlit Framework**: Chosen for rapid MVP development, eliminating need for separate frontend/backend
2. **Model Caching**: U-Net model loaded once and cached in memory to avoid reload overhead
3. **Synchronous Processing**: Simple request-response flow suitable for single-user analysis
4. **In-Memory Processing**: Images processed in memory without persistent storage for simplicity

## Components and Interfaces

### 1. Web Interface Layer (Streamlit)

**Responsibilities:**
- Render file upload widget
- Display parameter input fields with validation
- Show progress indicators during processing
- Display results (images, counts, density)

**Key Functions:**
- `render_upload_section()`: Creates file uploader and validates format
- `render_parameter_inputs()`: Creates input fields for dilution factor, pixel resolution, chamber depth
- `render_results()`: Displays segmented image, cell count, and density

### 2. Image Validation Module

**Responsibilities:**
- Validate uploaded file format (JPG/PNG)
- Check image dimensions and quality
- Convert images to standard format for processing

**Interface:**
```python
def validate_image(uploaded_file) -> tuple[bool, str, np.ndarray]:
    """
    Validates uploaded image file.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
        
    Returns:
        (is_valid, error_message, image_array)
    """
```

### 3. Parameter Validation Module

**Responsibilities:**
- Validate numeric inputs (positive values)
- Provide default values for common microscopy setups
- Calculate derived parameters

**Interface:**
```python
def validate_parameters(dilution_factor: float, 
                       pixel_resolution: float, 
                       chamber_depth: float) -> tuple[bool, str]:
    """
    Validates physical parameters.
    
    Returns:
        (is_valid, error_message)
    """
```

### 4. Segmentation Module

**Responsibilities:**
- Load and cache U-Net model
- Preprocess images for model input
- Perform inference to generate segmentation mask
- Post-process mask to binary format

**Interface:**
```python
class YeastSegmentationModel:
    def __init__(self, model_path: str):
        """Load pre-trained U-Net model."""
        
    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        Segment yeast cells in image.
        
        Args:
            image: RGB image array (H, W, 3)
            
        Returns:
            Binary segmentation mask (H, W)
        """
```

**Model Details:**
- Architecture: U-Net with ResNet34 encoder (from segmentation_models_pytorch)
- Input: 256x256 RGB images (resized from original)
- Output: Binary mask with cell regions
- Pre-trained on: BBBC038v1 or YeastNet dataset

### 5. Post-Processing Module

**Responsibilities:**
- Separate touching/overlapping cells using watershed algorithm
- Label individual cell instances
- Filter out noise and artifacts

**Interface:**
```python
def separate_cells(binary_mask: np.ndarray) -> np.ndarray:
    """
    Apply watershed algorithm to separate touching cells.
    
    Args:
        binary_mask: Binary segmentation mask
        
    Returns:
        Labeled mask where each cell has unique integer ID
    """
```

**Algorithm Steps:**
1. Distance transform on binary mask
2. Find local maxima as cell centers
3. Apply watershed from markers
4. Filter small regions (noise)

### 6. Cell Counting Module

**Responsibilities:**
- Count unique cell instances from labeled mask
- Calculate cell statistics (optional: size distribution)

**Interface:**
```python
def count_cells(labeled_mask: np.ndarray) -> int:
    """
    Count number of unique cells in labeled mask.
    
    Returns:
        Total cell count
    """
```

### 7. Density Calculation Module

**Responsibilities:**
- Calculate field of view volume from parameters
- Apply density formula
- Format output with appropriate units

**Interface:**
```python
def calculate_density(cell_count: int,
                     dilution_factor: float,
                     pixel_resolution: float,
                     chamber_depth: float,
                     image_width: int,
                     image_height: int) -> float:
    """
    Calculate cell density in cells/mL.
    
    Formula:
        FOV_area = (width * pixel_resolution) * (height * pixel_resolution) [μm²]
        FOV_volume = FOV_area * chamber_depth [μm³]
        FOV_volume_mL = FOV_volume * 1e-12 [mL]
        Density = (cell_count * dilution_factor) / FOV_volume_mL
        
    Returns:
        Cell density in cells/mL
    """
```

### 8. Visualization Module

**Responsibilities:**
- Overlay cell boundaries on original image
- Color-code cells for visibility
- Generate side-by-side comparison views

**Interface:**
```python
def create_visualization(original_image: np.ndarray,
                        labeled_mask: np.ndarray) -> np.ndarray:
    """
    Create visualization with cell outlines overlaid.
    
    Returns:
        RGB image with colored cell boundaries
    """
```

## Data Models

### ImageData
```python
@dataclass
class ImageData:
    """Container for uploaded image and metadata."""
    original: np.ndarray  # Original RGB image
    width: int
    height: int
    filename: str
```

### AnalysisParameters
```python
@dataclass
class AnalysisParameters:
    """Physical parameters for density calculation."""
    dilution_factor: float  # e.g., 10 for 1:10 dilution
    pixel_resolution: float  # microns per pixel
    chamber_depth: float  # microns (typically 100 for hemocytometer)
    
    def validate(self) -> tuple[bool, str]:
        """Validate all parameters are positive."""
        if self.dilution_factor <= 0:
            return False, "Dilution factor must be positive"
        if self.pixel_resolution <= 0:
            return False, "Pixel resolution must be positive"
        if self.chamber_depth <= 0:
            return False, "Chamber depth must be positive"
        return True, ""
```

### AnalysisResults
```python
@dataclass
class AnalysisResults:
    """Results from cell counting analysis."""
    cell_count: int
    density: float  # cells/mL
    segmentation_mask: np.ndarray  # Binary mask
    labeled_mask: np.ndarray  # Instance segmentation
    visualization: np.ndarray  # Overlay image
    parameters_used: AnalysisParameters
```


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: File format validation

*For any* uploaded file, if the file extension is not JPG or PNG (case-insensitive), then the validation function should return False and provide an error message indicating supported formats.

**Validates: Requirements 1.2, 1.3**

### Property 2: Parameter validation

*For any* set of analysis parameters (dilution factor, pixel resolution, chamber depth), the validation function should accept the parameters if and only if all three values are positive numbers greater than zero.

**Validates: Requirements 2.2, 2.3, 2.4, 2.5**

### Property 3: Segmentation produces binary mask

*For any* valid input image, the segmentation model should produce a binary mask with the same height and width as the input image, containing only values 0 and 1.

**Validates: Requirements 3.2**

### Property 4: Cell counting is non-negative

*For any* labeled mask produced by post-processing, the cell count should be a non-negative integer.

**Validates: Requirements 3.4**

### Property 5: Density calculation formula correctness

*For any* valid cell count, dilution factor, pixel resolution, chamber depth, and image dimensions, the calculated density should equal (cell_count × dilution_factor) / field_of_view_volume_mL, where field_of_view_volume_mL = (width × pixel_resolution) × (height × pixel_resolution) × chamber_depth × 1e-12.

**Validates: Requirements 5.1, 5.2**

### Property 6: Density scales linearly with dilution factor

*For any* valid analysis parameters and cell count, if the dilution factor is multiplied by a constant k, then the calculated density should also be multiplied by k.

**Validates: Requirements 5.2**

### Property 7: Visualization preserves image dimensions

*For any* original image and labeled mask, the generated visualization should have the same height and width as the original image.

**Validates: Requirements 4.1**

### Property 8: All cells have visual markers

*For any* labeled mask with n unique cell labels (excluding background), the visualization should contain n distinct colored boundaries or markers.

**Validates: Requirements 4.2**

### Property 9: Results contain all required information

*For any* completed analysis, the results object should contain cell_count (integer), density (float with units), visualization (image array), and all input parameters used.

**Validates: Requirements 6.1, 6.2, 6.4**

### Property 10: Model caching behavior

*For any* sequence of analysis requests, the segmentation model should be loaded exactly once during the first request and reused for subsequent requests.

**Validates: Requirements 8.2**

### Property 11: Parameter changes trigger recalculation

*For any* valid analysis state with results, if any parameter (dilution factor, pixel resolution, or chamber depth) is changed, the density value should be recalculated and differ from the previous value (unless the change results in the same calculated density).

**Validates: Requirements 5.5**

## Error Handling

### Input Validation Errors

**Invalid File Format:**
- Detection: Check file extension against whitelist ['.jpg', '.jpeg', '.png']
- Response: Return validation error with message "Unsupported file format. Please upload JPG or PNG images."
- User Impact: Upload rejected, user prompted to select valid file

**Invalid Parameters:**
- Detection: Check if dilution_factor <= 0, pixel_resolution <= 0, or chamber_depth <= 0
- Response: Display specific error message for each invalid parameter
- User Impact: Analysis button disabled until valid parameters entered

**Corrupted Image File:**
- Detection: OpenCV fails to decode image
- Response: Return error "Unable to read image file. File may be corrupted."
- User Impact: Upload rejected, user prompted to try different file

### Processing Errors

**Model Loading Failure:**
- Detection: Exception during model initialization
- Response: Display error "Failed to load segmentation model. Please contact support."
- User Impact: Application cannot perform analysis
- Recovery: Retry model loading on next request

**Segmentation Failure:**
- Detection: Model inference raises exception
- Response: Log error details, display user-friendly message "Analysis failed. Please try a different image."
- User Impact: No results displayed, user can upload new image
- Recovery: System remains functional for new requests

**Out of Memory:**
- Detection: Memory error during image processing
- Response: Display "Image too large to process. Please use a smaller image."
- User Impact: Analysis fails, user prompted to resize image
- Recovery: System remains functional after garbage collection

### Edge Cases

**Zero Cells Detected:**
- Handling: Return cell_count = 0, density = 0.0
- Display: Show message "No cells detected. Image may be empty or require different parameters."

**Extremely High Cell Density:**
- Handling: Process normally but may have reduced accuracy due to overlapping cells
- Display: Show warning "High cell density detected. Consider diluting sample for more accurate counts."

**Very Small Images:**
- Detection: Image dimensions < 64x64 pixels
- Response: Display warning "Image resolution is very low. Results may be inaccurate."
- Handling: Process anyway but flag results as low confidence

## Testing Strategy

The Yeast-Web-Counter will employ a dual testing approach combining unit tests and property-based tests to ensure comprehensive correctness validation.

### Property-Based Testing

**Framework:** We will use **Hypothesis** for Python, which is the standard property-based testing library for Python applications.

**Configuration:**
- Each property-based test will run a minimum of 100 iterations to ensure thorough coverage of the input space
- Each test will be tagged with a comment explicitly referencing the correctness property from this design document
- Tag format: `# Feature: yeast-web-counter, Property {number}: {property_text}`

**Property Test Coverage:**

1. **File Validation Properties (Property 1)**
   - Generate random file objects with various extensions
   - Test that only .jpg, .jpeg, .png are accepted (case-insensitive)
   - Test that invalid formats return appropriate error messages

2. **Parameter Validation Properties (Property 2)**
   - Generate random combinations of positive, negative, and zero values
   - Test that validation accepts only when all parameters > 0
   - Test that appropriate error messages are returned for each invalid case

3. **Segmentation Output Properties (Property 3)**
   - Generate random valid images of various sizes
   - Test that output mask dimensions match input
   - Test that mask contains only binary values

4. **Cell Counting Properties (Property 4)**
   - Generate random labeled masks
   - Test that count is always non-negative integer
   - Test that count matches number of unique labels (excluding background)

5. **Density Calculation Properties (Property 5, 6)**
   - Generate random valid parameters and cell counts
   - Test formula correctness: density = (count × dilution) / volume
   - Test linear scaling: density(k × dilution) = k × density(dilution)

6. **Visualization Properties (Property 7, 8)**
   - Generate random images and labeled masks
   - Test that visualization dimensions match original
   - Test that number of colored boundaries equals number of cells

7. **Results Completeness Properties (Property 9)**
   - Generate random analysis scenarios
   - Test that results contain all required fields
   - Test that parameters used are preserved in results

8. **Model Caching Properties (Property 10)**
   - Test that model is loaded once across multiple calls
   - Test that subsequent calls reuse cached model

9. **Recalculation Properties (Property 11)**
   - Generate random parameter changes
   - Test that density updates when parameters change
   - Test that density remains correct after recalculation

**Smart Generators:**
- Image generator: Create synthetic images with known cell patterns for validation
- Parameter generator: Focus on realistic ranges (dilution: 1-1000, resolution: 0.1-10 μm/pixel, depth: 10-200 μm)
- Mask generator: Create labeled masks with varying cell counts and distributions

### Unit Testing

Unit tests will complement property tests by covering specific examples and integration points:

1. **Specific Example Tests**
   - Test with known reference images and expected counts
   - Test with standard hemocytometer parameters (100μm depth, typical resolution)
   - Test edge case: empty image (0 cells)
   - Test edge case: single cell
   - Test edge case: touching cells requiring watershed separation

2. **Integration Tests**
   - Test complete pipeline: upload → validate → segment → count → calculate → visualize
   - Test UI state transitions: disabled → enabled controls
   - Test error propagation through pipeline

3. **Component Tests**
   - Test watershed algorithm separates touching cells
   - Test visualization overlay correctly combines images
   - Test model preprocessing (resize, normalization)

### Testing Workflow

1. **Implementation-First Development**: Implement each feature or component before writing corresponding tests
2. **Property Tests First**: Write property-based tests to verify universal correctness
3. **Unit Tests for Edge Cases**: Add unit tests for specific scenarios not covered by properties
4. **Integration Validation**: Test complete workflows end-to-end

### Test Organization

```
tests/
├── test_validation.py          # Property tests for file and parameter validation
├── test_segmentation.py        # Property tests for model output
├── test_calculation.py         # Property tests for density formulas
├── test_visualization.py       # Property tests for image generation
├── test_integration.py         # Unit tests for complete pipeline
└── test_edge_cases.py          # Unit tests for specific scenarios
```

Each property-based test will include the required tag comment linking it to the design document property it validates.
