# Requirements Document

## Introduction

Yeast-Web-Counter is a web-based microscopy image analysis system that enables users to upload yeast cell images, configure physical parameters, and receive automated cell counting and density calculations with visual segmentation results.

## Glossary

- **System**: The Yeast-Web-Counter web application
- **User**: A laboratory technician or researcher analyzing yeast samples
- **Yeast Image**: A microscopy photograph of yeast cells in JPG or PNG format
- **Segmentation Mask**: A binary or labeled image where each detected cell is outlined
- **Cell Density**: The concentration of cells per milliliter (Cells/mL)
- **Dilution Factor**: The ratio by which the original sample was diluted before imaging
- **Pixel Resolution**: The physical distance (in microns) represented by one pixel in the image
- **Chamber Depth**: The depth of the liquid layer in the counting chamber (typically 100μm for hemocytometers)
- **Field of View Volume**: The actual physical volume of liquid visible in the microscopy image

## Requirements

### Requirement 1

**User Story:** As a laboratory researcher, I want to upload microscopy images of yeast cells through a web interface, so that I can analyze them without installing desktop software.

#### Acceptance Criteria

1. WHEN a user accesses the web application THEN the System SHALL display a file upload interface
2. WHEN a user selects an image file THEN the System SHALL validate that the file format is JPG or PNG
3. IF a user uploads an unsupported file format THEN the System SHALL reject the upload and display an error message indicating supported formats
4. WHEN a valid image is uploaded THEN the System SHALL display a preview of the uploaded image
5. WHEN an image upload completes THEN the System SHALL enable the analysis controls

### Requirement 2

**User Story:** As a user, I want to configure physical parameters for my microscopy setup, so that the system can calculate accurate cell density measurements.

#### Acceptance Criteria

1. WHEN the web interface loads THEN the System SHALL display input fields for dilution factor, pixel resolution, and chamber depth
2. WHEN a user enters a dilution factor THEN the System SHALL accept positive numeric values greater than zero
3. WHEN a user enters pixel resolution THEN the System SHALL accept positive numeric values in microns per pixel
4. WHEN a user enters chamber depth THEN the System SHALL accept positive numeric values in microns
5. IF a user enters invalid parameter values THEN the System SHALL display validation error messages and prevent analysis

### Requirement 3

**User Story:** As a user, I want the system to automatically segment and count yeast cells in my uploaded image, so that I can obtain objective cell counts without manual counting.

#### Acceptance Criteria

1. WHEN a user initiates analysis with a valid image and parameters THEN the System SHALL process the image using a deep learning segmentation model
2. WHEN segmentation completes THEN the System SHALL identify individual cell boundaries in the image
3. WHEN cells overlap or touch THEN the System SHALL apply post-processing algorithms to separate individual cells
4. WHEN segmentation is complete THEN the System SHALL count the total number of detected cells
5. WHEN counting completes THEN the System SHALL store the cell count for density calculation

### Requirement 4

**User Story:** As a user, I want to see visual feedback showing which cells were detected, so that I can verify the accuracy of the automated counting.

#### Acceptance Criteria

1. WHEN cell segmentation completes THEN the System SHALL generate a visualization with cell boundaries overlaid on the original image
2. WHEN displaying results THEN the System SHALL render each detected cell with a distinct visual marker or outline
3. WHEN the visualization is generated THEN the System SHALL display it alongside the original image
4. WHEN multiple cells are detected THEN the System SHALL ensure all cell outlines are clearly visible and distinguishable

### Requirement 5

**User Story:** As a user, I want the system to calculate cell density in cells per milliliter, so that I can determine the concentration of my yeast culture.

#### Acceptance Criteria

1. WHEN cell counting completes THEN the System SHALL calculate the field of view volume using pixel resolution and chamber depth
2. WHEN calculating density THEN the System SHALL apply the formula: Density = (Cell Count × Dilution Factor) / Field of View Volume
3. WHEN density calculation completes THEN the System SHALL display the result in cells per milliliter
4. WHEN displaying density THEN the System SHALL format the value with appropriate precision and units
5. WHEN parameters change THEN the System SHALL recalculate density automatically

### Requirement 6

**User Story:** As a user, I want to see both the total cell count and calculated density in a clear results display, so that I can quickly obtain the measurements I need.

#### Acceptance Criteria

1. WHEN analysis completes THEN the System SHALL display the total cell count as an integer value
2. WHEN analysis completes THEN the System SHALL display the calculated cell density with units
3. WHEN displaying results THEN the System SHALL present the cell count, density, and visualization in a clear layout
4. WHEN results are displayed THEN the System SHALL show the input parameters used for the calculation

### Requirement 7

**User Story:** As a user, I want the application to be accessible through a web browser without installation, so that I can use it from any computer with internet access.

#### Acceptance Criteria

1. THE System SHALL be deployable as a web application accessible via HTTP/HTTPS
2. WHEN a user navigates to the application URL THEN the System SHALL load the interface in standard web browsers
3. THE System SHALL implement the user interface using Streamlit framework
4. THE System SHALL serve all functionality through the web interface without requiring client-side installation

### Requirement 8

**User Story:** As a user, I want the system to process images efficiently, so that I can analyze multiple samples in a reasonable timeframe.

#### Acceptance Criteria

1. WHEN an image is submitted for analysis THEN the System SHALL display a progress indicator during processing
2. WHEN processing begins THEN the System SHALL load the segmentation model into memory if not already loaded
3. WHEN the model performs inference THEN the System SHALL process the image through the neural network
4. WHEN post-processing is required THEN the System SHALL apply watershed or similar algorithms to separate touching cells
5. WHEN processing completes THEN the System SHALL display results within a reasonable time frame for typical microscopy images
