#!/bin/bash
# Download NCT-CRC-HE-100K training dataset

set -e

DATA_DIR="${1:-data}"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "Downloading NCT-CRC-HE-100K from Zenodo..."
wget -c https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip

echo "Extracting..."
unzip -q NCT-CRC-HE-100K.zip

echo "Cleaning up..."
rm NCT-CRC-HE-100K.zip

echo "Done. Dataset at: $DATA_DIR/NCT-CRC-HE-100K/"
echo "Expected structure:"
echo "  NCT-CRC-HE-100K/"
echo "    ADI/ BACK/ DEB/ LYM/ MUC/ MUS/ NORM/ STR/ TUM/"
