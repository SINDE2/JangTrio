# JangTrio
2025-2학기 프로젝트학기제
미세노이즈 기반 워터마킹을 활용한 딥페이크 예방 및 추적
<div id="top">

<!-- HEADER STYLE: CLASSIC -->
<div align="left">


# JANGTRIO

<em>Defend Digital Media with Invisible, Traceable Watermarks</em>

<!-- BADGES -->
<img src="https://img.shields.io/github/last-commit/SINDE2/JangTrio?style=flat&logo=git&logoColor=white&color=0080ff" alt="last-commit">
<img src="https://img.shields.io/github/languages/top/SINDE2/JangTrio?style=flat&color=0080ff" alt="repo-top-language">
<img src="https://img.shields.io/github/languages/count/SINDE2/JangTrio?style=flat&color=0080ff" alt="repo-language-count">

<em>Built with the tools and technologies:</em>

<img src="https://img.shields.io/badge/Markdown-000000.svg?style=flat&logo=Markdown&logoColor=white" alt="Markdown">
<img src="https://img.shields.io/badge/TensorFlow-FF6F00.svg?style=flat&logo=TensorFlow&logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/scikitlearn-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white" alt="scikitlearn">
<img src="https://img.shields.io/badge/tqdm-FFC107.svg?style=flat&logo=tqdm&logoColor=black" alt="tqdm">
<img src="https://img.shields.io/badge/NumPy-013243.svg?style=flat&logo=NumPy&logoColor=white" alt="NumPy">
<img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat&logo=Python&logoColor=white" alt="Python">

</div>
<br>

---

## Table of Contents

- [Overview](#overview)
- [Getting Started](#getting-started)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
    - [Usage](#usage)
    - [Testing](#testing)
- [Features](#features)

---

## Overview

JangTrio is a cutting-edge developer toolset focused on protecting digital media integrity through micro-noise based watermarking and deepfake detection. It provides a modular architecture for face extraction, manipulation, and attribution, enabling seamless integration into complex workflows.

**Why JangTrio?**

This project aims to prevent and trace deepfakes with innovative watermarking techniques. The core features include:

- 🧩 **🔍 Pattern Visualization:** Generate detailed noise residuals to analyze subtle manipulations.
- 🎯 **🖼️ Modular Face Pipeline:** Extract, train, and convert faces with flexible configuration options.
- ⚙️ **🚀 GPU-Accelerated Workflows:** Support for efficient training and inference on CPU and GPU.
- 🔐 **🔑 Secure Embedding:** Encode messages within images for robust digital asset protection.
- 🧠 **🤖 Deepfake Detection:** Integrate neural modules for identity verification and manipulation analysis.

---

## Features

|      | Component            | Details                                                                                     |
| :--- | :------------------- | :------------------------------------------------------------------------------------------ |
| ⚙️  | **Architecture**     | <ul><li>Modular design separating core functionalities (e.g., image processing, ML models)</li><li>Uses Python packages for extensibility</li></ul> |
| 🔩 | **Code Quality**     | <ul><li>Follows PEP 8 standards</li><li>Includes docstrings and type hints</li><li>Structured directory with clear separation of concerns</li></ul> |
| 📄 | **Documentation**    | <ul><li>Basic README with project overview</li><li>Comments and docstrings in code</li><li>Potential for further docs via markdown files</li></ul> |
| 🔌 | **Integrations**     | <ul><li>Leverages external ML libraries: TensorFlow, PyTorch, facenet-pytorch</li><li>Uses OpenCV, Pillow for image processing</li><li>Supports ffmpy and imageio for multimedia handling</li></ul> |
| 🧩 | **Modularity**       | <ul><li>Separate modules for ML models, image/video processing, utilities</li><li>Configurable via requirements.txt and environment variables</li></ul> |
| 🧪 | **Testing**          | <ul><li>Indicates presence of test scripts (not detailed)</li><li>Likely uses standard Python testing frameworks (e.g., unittest, pytest)</li></ul> |
| ⚡️  | **Performance**      | <ul><li>Utilizes optimized libraries: NumPy, TensorFlow CPU version, Torch</li><li>Parallel processing with psutil, tqdm for progress</li></ul> |
| 🛡️ | **Security**         | <ul><li>Minimal explicit security features; relies on standard Python security practices</li><li>Potential vulnerabilities in dependencies if not updated</li></ul> |
| 📦 | **Dependencies**     | <ul><li>Managed via requirements.txt</li><li>Includes ML, image processing, and utility libraries (e.g., scikit-learn, kornia, lpips)</li></ul> |

---

### Project Index

<details open>
	<summary><b><code>JANGTRIO/</code></b></summary>
	<!-- __root__ Submodule -->
	<details>
		<summary><b>__root__</b></summary>
		<blockquote>
			<div class='directory-path' style='padding: 8px 0; color: #666;'>
				<code><b>⦿ __root__</b></code>
			<table style='width: 100%; border-collapse: collapse;'>
			<thead>
				<tr style='background-color: #f8f9fa;'>
					<th style='width: 30%; text-align: left; padding: 8px;'>File Name</th>
					<th style='text-align: left; padding: 8px;'>Summary</th>
				</tr>
			</thead>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/README.md'>README.md</a></b></td>
					<td style='padding: 8px;'>- Provides an overview of JangTrio, a project focused on utilizing micro-noise based watermarking to prevent and trace deepfakes<br>- The documentation highlights the systems purpose within the broader architecture, emphasizing its role in safeguarding digital media integrity through innovative watermarking techniques designed for detection and attribution of manipulated content.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/requirements.txt'>requirements.txt</a></b></td>
					<td style='padding: 8px;'>- Defines project dependencies essential for face swapping and pipeline operations, ensuring compatibility across various modules such as image processing, machine learning, and GPU acceleration<br>- Facilitates a cohesive environment for executing face manipulation tasks, model training, and inference within the larger architecture, supporting both CPU and GPU workflows for efficient and accurate face-related transformations.</td>
				</tr>
			</table>
		</blockquote>
	</details>
	<!-- pipeline Submodule -->
	<details>
		<summary><b>pipeline</b></summary>
		<blockquote>
			<div class='directory-path' style='padding: 8px 0; color: #666;'>
				<code><b>⦿ pipeline</b></code>
			<table style='width: 100%; border-collapse: collapse;'>
			<thead>
				<tr style='background-color: #f8f9fa;'>
					<th style='width: 30%; text-align: left; padding: 8px;'>File Name</th>
					<th style='text-align: left; padding: 8px;'>Summary</th>
				</tr>
			</thead>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/pipeline/FF_scripts.py'>FF_scripts.py</a></b></td>
					<td style='padding: 8px;'>- Orchestrates the entire faceswap pipeline by managing face extraction, model training, and face conversion processes<br>- Facilitates flexible configuration for input data, model selection, and processing options, enabling seamless execution of face swapping tasks from raw footage to final output<br>- Supports both full pipeline runs and isolated conversion, ensuring adaptability within the overall architecture.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/pipeline/__init.py__'>__init.py__</a></b></td>
					<td style='padding: 8px;'>- Initialize the pipeline package, establishing the core structure and namespace for orchestrating data processing workflows<br>- It facilitates modular integration of pipeline components, enabling seamless execution and management of data transformation tasks within the overall architecture<br>- This setup ensures a cohesive foundation for building scalable, maintainable data pipelines across the project.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/pipeline/train_wrapper.py'>train_wrapper.py</a></b></td>
					<td style='padding: 8px;'>- Facilitates training of face swap models by wrapping the faceswap CLI, managing training data, model storage, and configuration parameters<br>- Integrates user-defined options such as model type, batch size, iterations, and GPU filtering, enabling streamlined and customizable model training workflows within the larger face swap architecture.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/pipeline/convert_wrapper.py'>convert_wrapper.py</a></b></td>
					<td style='padding: 8px;'>- Facilitates the conversion process within the faceswap pipeline by orchestrating the application of trained models to input images or frames, producing transformed outputs<br>- It acts as a wrapper around core face-swapping functionalities, enabling flexible parameterization for mask types, blurring, and GPU filtering, thereby integrating the conversion step seamlessly into the overall architecture.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/pipeline/extract_wrapper.py'>extract_wrapper.py</a></b></td>
					<td style='padding: 8px;'>- Facilitates face extraction from input images or videos by configuring and invoking the face-swap extraction process<br>- Integrates parameters for detector type, alignment method, resizing, masking, and GPU filtering, ensuring flexible and efficient preprocessing within the broader face manipulation pipeline<br>- Supports seamless setup of extraction tasks aligned with the overall architectures focus on modular, scalable face processing.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/pipeline/base.py'>base.py</a></b></td>
					<td style='padding: 8px;'>- Provides a centralized utility to execute the faceswap.py script as a subprocess, managing environment setup, real-time logging, and error handling<br>- Integrates with the broader pipeline architecture to facilitate face swapping operations, ensuring consistent execution and error reporting across the project’s facial manipulation workflows.</td>
				</tr>
			</table>
		</blockquote>
	</details>
	<!-- DualDefense Submodule -->
	<details>
		<summary><b>DualDefense</b></summary>
		<blockquote>
			<div class='directory-path' style='padding: 8px 0; color: #666;'>
				<code><b>⦿ DualDefense</b></code>
			<table style='width: 100%; border-collapse: collapse;'>
			<thead>
				<tr style='background-color: #f8f9fa;'>
					<th style='width: 30%; text-align: left; padding: 8px;'>File Name</th>
					<th style='text-align: left; padding: 8px;'>Summary</th>
				</tr>
			</thead>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/visualize_pattern_only.py'>visualize_pattern_only.py</a></b></td>
					<td style='padding: 8px;'>- Generates visual representations of noise residual patterns from face-swapped images to highlight subtle distortion features<br>- Facilitates analysis of manipulated facial regions by extracting and amplifying fine noise textures, then compiles the results into a compressed archive for further examination or model training within the broader face manipulation detection architecture.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/df_model.py'>df_model.py</a></b></td>
					<td style='padding: 8px;'>- Implements a face recognition and transformation module that simulates face swapping between two identities<br>- It leverages a pretrained face embedding model to extract features and applies simple image alterations to mimic different personas<br>- This component integrates into the broader architecture to facilitate identity manipulation and verification within the deepfake or face synthesis pipeline.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/decoder_fs.py'>decoder_fs.py</a></b></td>
					<td style='padding: 8px;'>- Defines a neural network decoder that transforms input images into fixed-size message vectors<br>- It extracts hierarchical features through convolutional layers, applies pooling for spatial reduction, and outputs normalized message representations<br>- This component integrates into the broader architecture to facilitate encoding visual information into compact, machine-readable messages for downstream tasks.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/train.py'>train.py</a></b></td>
					<td style='padding: 8px;'>- Facilitates training of the DualDefense model for robust image and message embedding, incorporating adversarial learning to enhance security against tampering<br>- Manages dataset loading, data augmentation, model optimization, checkpointing, and performance visualization, ensuring effective model convergence and preservation of the dual-purpose neural network within the overall architecture.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/README.md'>README.md</a></b></td>
					<td style='padding: 8px;'>- Provides an overview of the DualDefense project, outlining its core purpose and how it integrates within the overall architecture<br>- Highlights the system’s primary function to enhance security through dual-layer defense mechanisms, ensuring robust protection and seamless coordination across components<br>- Serves as a foundational guide for understanding the projects strategic role in safeguarding digital assets.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/DiffJPEG.py'>DiffJPEG.py</a></b></td>
					<td style='padding: 8px;'>- Implements a differentiable JPEG compression module that simulates the entire JPEG process, including color space conversion, block-wise DCT, quantization, and inverse transformation<br>- Facilitates end-to-end training of models involving JPEG artifacts, enabling tasks like image compression optimization, artifact removal, or robustness testing within the broader image processing architecture.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/train_gpu.py'>train_gpu.py</a></b></td>
					<td style='padding: 8px;'>- Facilitates training of a dual-defense model that embeds and reconstructs messages within images, enhancing biometric security<br>- Coordinates dataset loading, data augmentation, and model optimization across multiple epochs, while saving best-performing models and visualizing training progress<br>- Integrates adversarial training to improve robustness against attacks, supporting the overall architectures goal of secure, resilient biometric verification.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/encoder_fs.py'>encoder_fs.py</a></b></td>
					<td style='padding: 8px;'>- Implements a ResNet-based U-Net architecture enhanced with attention mechanisms for image segmentation tasks<br>- Integrates message-driven feature modulation and channel-spatial attention modules to improve focus on relevant regions, facilitating more accurate and context-aware segmentation within the overall deep learning framework<br>- This module serves as the core encoder-decoder component for processing and refining visual data.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/DualDefense_gan_fs160.py'>DualDefense_gan_fs160.py</a></b></td>
					<td style='padding: 8px;'>- Implements a dual-defense architecture combining encoding, decoding, and adversarial components to enhance image security and authenticity verification<br>- It integrates a ResNet-based encoder, a decoder, a deepfake detection model, and a discriminator to facilitate robust manipulation detection and message embedding within images, supporting the overall systems goal of safeguarding digital media integrity.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/discriminator.py'>discriminator.py</a></b></td>
					<td style='padding: 8px;'>- Defines a discriminator model that evaluates the authenticity of images within the project’s generative adversarial framework<br>- It processes input images through convolutional layers to extract features and outputs a probability indicating whether an image is real or generated<br>- This component is essential for adversarial training, guiding the generator to produce more realistic images in the overall architecture.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/dataset160.py'>dataset160.py</a></b></td>
					<td style='padding: 8px;'>- Provides functionality to load, preprocess, and partition image datasets into training, validation, and testing subsets<br>- Ensures robust image discovery across nested directories and facilitates dataset splitting with customizable transforms, supporting scalable and organized data management within the overall architecture<br>- This module streamlines dataset preparation for machine learning workflows, promoting reproducibility and efficient model training.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/generate_encoded_only.py'>generate_encoded_only.py</a></b></td>
					<td style='padding: 8px;'>- Performs batch-wise encoding of all images within a specified dataset, preserving folder structure<br>- Utilizes a pre-trained model to generate encoded images with embedded messages, saving them in an organized directory hierarchy<br>- Facilitates large-scale data augmentation or watermarking by efficiently processing and storing encoded outputs while maintaining original dataset organization.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/extract_one.py'>extract_one.py</a></b></td>
					<td style='padding: 8px;'>- Extracts a single representative image per individual from the LFW dataset, creating a streamlined subset for efficient face recognition tasks<br>- This process simplifies the dataset by selecting the first available photo for each person, facilitating faster model training and evaluation while maintaining diverse identities within the dataset.</td>
				</tr>
				<tr style='border-bottom: 1px solid #eee;'>
					<td style='padding: 8px;'><b><a href='https://github.com/SINDE2/JangTrio/blob/master/DualDefense/test_fs.py'>test_fs.py</a></b></td>
					<td style='padding: 8px;'>- Test_fs.pyThis script serves as a testing and evaluation utility within the DualDefense project, primarily focusing on assessing the robustness and effectiveness of the DualDefense model against various image perturbations and adversarial attacks<br>- It orchestrates the loading of datasets, applies transformations, and evaluates the models performance, including metrics like perceptual similarity (LPIPS) and image quality<br>- By doing so, it provides critical insights into the model's ability to defend against adversarial threats, supporting the overall architecture's goal of enhancing image security and integrity in the system.</td>
				</tr>
			</table>
		</blockquote>
	</details>
</details>

---

## Getting Started

### Prerequisites

This project requires the following dependencies:

- **Programming Language:** Python
- **Package Manager:** Pip

### Installation

Build JangTrio from the source and install dependencies:

1. **Clone the repository:**

    ```sh
    ❯ git clone https://github.com/SINDE2/JangTrio
    ```

2. **Navigate to the project directory:**

    ```sh
    ❯ cd JangTrio
    ```

3. **Install the dependencies:**

**Using [pip](https://pypi.org/project/pip/):**

```sh
❯ pip install -r requirements.txt
```

### Usage

Run the project with:

**Using [pip](https://pypi.org/project/pip/):**

```sh
python {entrypoint}
```

### Testing

Jangtrio uses the {__test_framework__} test framework. Run the test suite with:

**Using [pip](https://pypi.org/project/pip/):**

```sh
pytest
```

---

<div align="left"><a href="#top">⬆ Return</a></div>

---
