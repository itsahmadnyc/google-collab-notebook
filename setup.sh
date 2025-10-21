#!/bin/bash

# Glaucoma Detection Project Setup Script
# This script sets up the complete environment for the project

set -e  # Exit on error

echo "========================================================================"
echo "Glaucoma Detection & Classification Project Setup"
echo "========================================================================"
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check Python version
print_status "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
print_success "Python version: $PYTHON_VERSION"

# Check if virtual environment exists
if [ -d "venv" ]; then
    print_warning "Virtual environment already exists. Skipping creation."
else
    print_status "Creating virtual environment..."
    python3 -m venv venv
    print_success "Virtual environment created"
fi

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate
print_success "Virtual environment activated"

# Upgrade pip
print_status "Upgrading pip..."
pip install --upgrade pip --quiet

# Install dependencies
print_status "Installing dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    print_success "Dependencies installed successfully"
else
    print_error "requirements.txt not found!"
    exit 1
fi

# Create necessary directories
print_status "Creating directory structure..."
mkdir -p data/raw/sm13
mkdir -p data/raw/pahud
mkdir -p data/processed/sm13
mkdir -p data/processed/pahud
mkdir -p data/split
mkdir -p checkpoints/rtdetr
mkdir -p checkpoints/efficientnet
mkdir -p results/gradcam
mkdir -p results/shap
mkdir -p results/embeddings
mkdir -p experiments/rtdetr
mkdir -p experiments/efficientnet
mkdir -p experiments/tensorboard
mkdir -p logs
print_success "Directory structure created"

# Check for Kaggle credentials
print_status "Checking Kaggle API credentials..."
if [ -f "$HOME/.kaggle/kaggle.json" ]; then
    print_success "Kaggle credentials found"
else
    print_warning "Kaggle credentials not found!"
    echo ""
    echo "To download the SM-13 dataset, you need to set up Kaggle API:"
    echo "1. Go to https://www.kaggle.com/account"
    echo "2. Click 'Create New API Token'"
    echo "3. Move kaggle.json to ~/.kaggle/"
    echo "4. Run: chmod 600 ~/.kaggle/kaggle.json"
    echo ""
fi

# Check for CUDA availability
print_status "Checking CUDA availability..."
python3 -c "import torch; print('CUDA available: ' + str(torch.cuda.is_available())); print('CUDA version: ' + str(torch.version.cuda) if torch.cuda.is_available() else 'CPU only')" 2>/dev/null || print_warning "PyTorch not installed yet"

# Check for git
print_status "Checking git installation..."
if command -v git &> /dev/null; then
    GIT_VERSION=$(git --version)
    print_success "$GIT_VERSION"
else
    print_warning "Git not found. Required for downloading Pahud dataset."
fi

# Initialize git repository if not already initialized
if [ ! -d ".git" ]; then
    print_status "Initializing git repository..."
    git init
    print_success "Git repository initialized"
else
    print_success "Git repository already exists"
fi

# Create .env file template if it doesn't exist
if [ ! -f ".env" ]; then
    print_status "Creating .env template..."
    cat > .env << EOL
# Environment variables for Glaucoma Detection Project

# Weights & Biases
WANDB_API_KEY=your_wandb_api_key_here
WANDB_PROJECT=glaucoma-pipeline
WANDB_ENTITY=your_username

# Paths
DATA_DIR=data
CHECKPOINT_DIR=checkpoints
RESULTS_DIR=results
EXPERIMENTS_DIR=experiments

# Training settings
DEVICE=cuda  # Options: cuda, cpu, mps
SEED=42

# Logging
LOG_LEVEL=INFO
EOL
    print_success ".env template created"
    print_warning "Please edit .env file with your credentials"
else
    print_success ".env file already exists"
fi

echo ""
echo "========================================================================"
echo "Setup Complete!"
echo "========================================================================"
echo ""
echo "Next steps:"
echo ""
echo "1. Activate the virtual environment (if not already active):"
echo "   ${GREEN}source venv/bin/activate${NC}"
echo ""
echo "2. Set up Kaggle API credentials (if not done):"
echo "   - Visit: https://www.kaggle.com/account"
echo "   - Create API token and place in ~/.kaggle/kaggle.json"
echo ""
echo "3. Download datasets:"
echo "   ${GREEN}python src/data/download.py --dataset all${NC}"
echo ""
echo "4. Preprocess images:"
echo "   ${GREEN}python src/data/preprocessing.py --input data/raw/sm13 --output data/processed/sm13 --resize 640 640${NC}"
echo ""
echo "5. Split dataset:"
echo "   ${GREEN}python src/data/split_dataset.py --input data/processed/sm13 --output data/split/sm13${NC}"
echo ""
echo "6. Start training:"
echo "   See QUICKSTART.md for detailed training instructions"
echo ""
echo "For more information, see:"
echo "  - README.md: Comprehensive project documentation"
echo "  - QUICKSTART.md: Quick start guide"
echo "  - config/: Configuration files"
echo ""
echo "========================================================================"
