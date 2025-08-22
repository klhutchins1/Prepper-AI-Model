# Data Consolidation Plan

## Current State Analysis

### Process-Books Data Structure
```
Process-Books/data/
├── rag_ready/          # RAG-ready documents (JSON files)
├── enhanced/           # Enhanced processed documents
├── processed/          # Basic processed documents
├── cleaned_rag_ready/  # Cleaned RAG-ready documents
└── raw/               # Raw input documents
```

### Main Data Directory Structure
```
data/
├── knowledge_distillation/  # Knowledge distillation data
├── models/                  # AI models
├── input/                   # Input documents
├── enhanced_backup/         # Enhanced backup
├── rag_ready/              # RAG-ready documents
├── output/                 # Output documents
├── temp/                   # Temporary files
├── metadata/               # Document metadata
├── processed/              # Processed documents
├── vectorstore/            # Vector store data
├── cache/                  # Cache files
└── knowledge_graph/        # Knowledge graph data
```

## Consolidation Strategy

### 1. Create Unified Data Structure
```
data/
├── documents/              # All document-related data
│   ├── raw/               # Raw input documents
│   ├── processed/         # Basic processed documents
│   ├── enhanced/          # Enhanced processed documents
│   ├── rag_ready/         # RAG-ready documents
│   └── cleaned/           # Cleaned documents
├── models/                 # AI models
├── vectorstore/            # Vector store data
├── cache/                  # Cache files
├── knowledge_graph/        # Knowledge graph data
├── knowledge_distillation/ # Knowledge distillation data
├── metadata/               # Document metadata
└── temp/                   # Temporary files
```

### 2. Data Migration Steps

#### Step 1: Create New Directory Structure
```bash
# Create new unified structure
mkdir -p data/documents/{raw,processed,enhanced,rag_ready,cleaned}
```

#### Step 2: Move Process-Books Data
```bash
# Move Process-Books data to centralized location
mv Process-Books/data/raw/* data/documents/raw/
mv Process-Books/data/processed/* data/documents/processed/
mv Process-Books/data/enhanced/* data/documents/enhanced/
mv Process-Books/data/rag_ready/* data/documents/rag_ready/
mv Process-Books/data/cleaned_rag_ready/* data/documents/cleaned/
```

#### Step 3: Merge Existing Data
```bash
# Merge existing main data directory
mv data/input/* data/documents/raw/
mv data/processed/* data/documents/processed/
mv data/enhanced_backup/* data/documents/enhanced/
mv data/rag_ready/* data/documents/rag_ready/
```

#### Step 4: Clean Up Duplicates
```bash
# Remove duplicate directories
rm -rf data/input data/enhanced_backup
rm -rf Process-Books/data
```

### 3. Update Process-Books Configuration

#### Update default_config.json
```json
{
  "input_dir": "../data/documents/raw",
  "output_dir": "../data/documents/processed",
  "metadata_dir": "../data/metadata",
  "enhanced_dir": "../data/documents/enhanced",
  "rag_ready_dir": "../data/documents/rag_ready",
  "cleaned_dir": "../data/documents/cleaned"
}
```

#### Update ConfigManager
- Modify path resolution to use centralized data directory
- Add support for new directory structure
- Update relative path handling

### 4. Update RAG Pipeline Configuration

#### Update RAG config to use new paths
```json
{
  "processing": {
    "input_directory": "data/documents/rag_ready",
    "output_directory": "data/documents/processed",
    "supported_formats": [
      "_processed.txt",
      "_RAG_READY.txt",
      "_text.txt",
      ".json"
    ]
  }
}
```

### 5. Update Core Infrastructure

#### Update PathManager
- Add methods for new document structure
- Update path resolution logic
- Add validation for new structure

#### Update all components to use centralized paths
- RAG Pipeline
- Knowledge Distillation
- Inference Engine
- All processing scripts

## Implementation Plan

### Phase 1: Preparation
1. Create backup of current data
2. Create new directory structure
3. Update configuration files

### Phase 2: Migration
1. Move Process-Books data
2. Merge existing data
3. Remove duplicates
4. Validate data integrity

### Phase 3: Configuration Updates
1. Update Process-Books config
2. Update RAG Pipeline config
3. Update core infrastructure
4. Test all components

### Phase 4: Validation
1. Test Process-Books with new paths
2. Test RAG Pipeline with new paths
3. Verify all data is accessible
4. Update documentation

## Benefits

1. **Single Source of Truth**: All data in one location
2. **Easier Management**: Unified data structure
3. **Better Organization**: Clear separation of data types
4. **Reduced Duplication**: No more scattered data
5. **Simplified Configuration**: Centralized path management
6. **Easier Backup**: Single location to backup
7. **Better Scalability**: Organized for growth

## Risk Mitigation

1. **Backup Before Migration**: Create full backup
2. **Incremental Migration**: Move data in stages
3. **Validation at Each Step**: Verify data integrity
4. **Rollback Plan**: Ability to revert if needed
5. **Testing**: Test all components after migration
