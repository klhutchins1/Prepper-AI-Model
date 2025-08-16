"""
Entity extraction module for knowledge graph construction.

This module provides named entity recognition (NER) functionality specifically
tailored for survival, medical, and technical content.
"""

import logging
import spacy
from typing import List, Dict, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import re

logger = logging.getLogger(__name__)

@dataclass
class Entity:
    """Represents an extracted entity with its metadata."""
    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Normalize entity text and validate."""
        self.text = self.text.strip()
        if not self.text:
            raise ValueError("Entity text cannot be empty")
    
    def __hash__(self):
        """Make entity hashable for deduplication."""
        return hash((self.text.lower(), self.label))
    
    def __eq__(self, other):
        """Compare entities for equality."""
        if not isinstance(other, Entity):
            return False
        return (self.text.lower() == other.text.lower() and 
                self.label == other.label)

class EntityExtractor:
    """
    Extracts named entities from text using spaCy and custom patterns.
    
    Supports both standard NER (Person, Organization, Location, etc.) and
    domain-specific entities relevant to survival/prepper content.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the entity extractor.
        
        Args:
            config: Configuration dictionary with entity extraction settings
        """
        self.config = config
        self.entity_config = config.get('knowledge_graph', {}).get('entity_extraction', {})
        
        # Load spaCy model
        model_name = self.entity_config.get('spacy_model', 'en_core_web_sm')
        try:
            self.nlp = spacy.load(model_name)
            logger.info(f"Loaded spaCy model: {model_name}")
        except OSError:
            logger.warning(f"spaCy model {model_name} not found. Installing...")
            spacy.cli.download(model_name)
            self.nlp = spacy.load(model_name)
        
        # Custom entity patterns for survival/prepper domain
        self.custom_patterns = self._load_custom_patterns()
        
        # Entity categories relevant to survival content
        self.survival_entities = {
            'SURVIVAL_TECHNIQUE': ['fire starting', 'shelter building', 'water purification', 'navigation'],
            'MEDICAL_PROCEDURE': ['CPR', 'first aid', 'suturing', 'tourniquet'],
            'EQUIPMENT': ['compass', 'water filter', 'fire starter', 'survival knife'],
            'PLANT': ['edible plants', 'medicinal herbs', 'poisonous plants'],
            'ANIMAL': ['wild animals', 'dangerous animals', 'game animals'],
            'LOCATION_TYPE': ['campsite', 'water source', 'shelter location', 'escape route'],
            'SKILL': ['knot tying', 'trapping', 'fishing', 'hunting'],
            'EMERGENCY': ['natural disaster', 'medical emergency', 'survival situation']
        }
        
        # Add custom entity patterns to spaCy pipeline
        self._setup_custom_entities()
        
        logger.info("Entity extractor initialized successfully")
    
    def _load_custom_patterns(self) -> Dict[str, List[str]]:
        """Load custom entity patterns from configuration."""
        patterns = self.entity_config.get('custom_patterns', {})
        
        # Add default survival patterns if not specified
        if not patterns:
            patterns = {
                'SURVIVAL_TECHNIQUE': [
                    r'\b(?:fire\s+starting|shelter\s+building|water\s+purification|navigation)\b',
                    r'\b(?:survival\s+technique|emergency\s+procedure)\b'
                ],
                'MEDICAL_PROCEDURE': [
                    r'\b(?:CPR|first\s+aid|suturing|tourniquet|bandaging)\b',
                    r'\b(?:medical\s+procedure|emergency\s+care)\b'
                ],
                'EQUIPMENT': [
                    r'\b(?:compass|water\s+filter|fire\s+starter|survival\s+knife)\b',
                    r'\b(?:survival\s+gear|emergency\s+equipment)\b'
                ]
            }
        
        return patterns
    
    def _setup_custom_entities(self):
        """Add custom entity patterns to spaCy pipeline."""
        ruler = self.nlp.get_pipe("entity_ruler") if "entity_ruler" in self.nlp.pipe_names else self.nlp.add_pipe("entity_ruler")
        
        patterns = []
        for label, pattern_list in self.custom_patterns.items():
            for pattern in pattern_list:
                patterns.append({
                    "label": label,
                    "pattern": pattern
                })
        
        ruler.add_patterns(patterns)
        logger.info(f"Added {len(patterns)} custom entity patterns")
    
    def extract_entities(self, text: str, include_metadata: bool = True) -> List[Entity]:
        """
        Extract entities from text using spaCy and custom patterns.
        
        Args:
            text: Input text to extract entities from
            include_metadata: Whether to include additional metadata
            
        Returns:
            List of extracted entities
        """
        if not text or not text.strip():
            return []
        
        try:
            doc = self.nlp(text)
            entities = []
            
            # Extract spaCy entities
            for ent in doc.ents:
                entity = Entity(
                    text=ent.text,
                    label=ent.label_,
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=1.0
                )
                
                if include_metadata:
                    entity.metadata = {
                        'spacy_label': ent.label_,
                        'spacy_description': spacy.explain(ent.label_),
                        'is_survival_related': self._is_survival_related(ent.text, ent.label_)
                    }
                
                entities.append(entity)
            
            # Extract custom pattern entities
            custom_entities = self._extract_custom_entities(text)
            entities.extend(custom_entities)
            
            # Deduplicate entities
            unique_entities = self._deduplicate_entities(entities)
            
            logger.debug(f"Extracted {len(unique_entities)} entities from text")
            return unique_entities
            
        except Exception as e:
            logger.error(f"Error extracting entities: {e}")
            return []
    
    def _extract_custom_entities(self, text: str) -> List[Entity]:
        """Extract entities using custom regex patterns."""
        entities = []
        
        for label, pattern_list in self.custom_patterns.items():
            for pattern in pattern_list:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    entity = Entity(
                        text=match.group(),
                        label=label,
                        start=match.start(),
                        end=match.end(),
                        confidence=0.9  # Slightly lower confidence for regex matches
                    )
                    entity.metadata = {
                        'pattern_matched': pattern,
                        'is_custom_pattern': True
                    }
                    entities.append(entity)
        
        return entities
    
    def _is_survival_related(self, text: str, label: str) -> bool:
        """Check if an entity is related to survival/prepper content."""
        text_lower = text.lower()
        
        # Check against survival entity categories
        for category, keywords in self.survival_entities.items():
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    return True
        
        # Check for survival-related labels
        survival_labels = {'PERSON', 'ORG', 'GPE', 'LOC', 'PRODUCT', 'EVENT'}
        if label in survival_labels:
            return True
        
        return False
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """Remove duplicate entities, keeping the one with highest confidence."""
        entity_dict = {}
        
        for entity in entities:
            key = (entity.text.lower(), entity.label)
            if key not in entity_dict or entity.confidence > entity_dict[key].confidence:
                entity_dict[key] = entity
        
        return list(entity_dict.values())
    
    def extract_entities_batch(self, texts: List[str], include_metadata: bool = True) -> List[List[Entity]]:
        """
        Extract entities from multiple texts in batch.
        
        Args:
            texts: List of input texts
            include_metadata: Whether to include additional metadata
            
        Returns:
            List of entity lists, one per input text
        """
        results = []
        
        for text in texts:
            entities = self.extract_entities(text, include_metadata)
            results.append(entities)
        
        return results
    
    def get_entity_statistics(self, entities: List[Entity]) -> Dict:
        """Get statistics about extracted entities."""
        if not entities:
            return {}
        
        stats = {
            'total_entities': len(entities),
            'unique_entities': len(set(entities)),
            'label_distribution': defaultdict(int),
            'survival_related_count': 0,
            'confidence_stats': {
                'min': min(e.confidence for e in entities),
                'max': max(e.confidence for e in entities),
                'avg': sum(e.confidence for e in entities) / len(entities)
            }
        }
        
        for entity in entities:
            stats['label_distribution'][entity.label] += 1
            if entity.metadata.get('is_survival_related', False):
                stats['survival_related_count'] += 1
        
        return dict(stats)
    
    def filter_entities_by_label(self, entities: List[Entity], labels: Set[str]) -> List[Entity]:
        """Filter entities by their labels."""
        return [e for e in entities if e.label in labels]
    
    def filter_entities_by_confidence(self, entities: List[Entity], min_confidence: float) -> List[Entity]:
        """Filter entities by minimum confidence threshold."""
        return [e for e in entities if e.confidence >= min_confidence]




