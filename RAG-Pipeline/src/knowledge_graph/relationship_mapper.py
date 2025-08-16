"""
Relationship mapping module for knowledge graph construction.

This module identifies and maps relationships between entities extracted from text,
with a focus on survival, medical, and technical relationships.
"""

import logging
from typing import List, Dict, Optional, Set, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import re
from .entity_extractor import Entity

logger = logging.getLogger(__name__)

@dataclass
class Relationship:
    """Represents a relationship between two entities."""
    source_entity: Entity
    target_entity: Entity
    relationship_type: str
    confidence: float = 1.0
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate relationship."""
        if not self.source_entity or not self.target_entity:
            raise ValueError("Both source and target entities must be provided")
        if not self.relationship_type:
            raise ValueError("Relationship type must be specified")
    
    def __hash__(self):
        """Make relationship hashable for deduplication."""
        return hash((
            self.source_entity.text.lower(),
            self.target_entity.text.lower(),
            self.relationship_type
        ))
    
    def __eq__(self, other):
        """Compare relationships for equality."""
        if not isinstance(other, Relationship):
            return False
        return (self.source_entity.text.lower() == other.source_entity.text.lower() and
                self.target_entity.text.lower() == other.target_entity.text.lower() and
                self.relationship_type == other.relationship_type)

class RelationshipMapper:
    """
    Maps relationships between entities using rule-based and pattern-based approaches.
    
    Identifies relationships relevant to survival, medical, and technical content.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the relationship mapper.
        
        Args:
            config: Configuration dictionary with relationship mapping settings
        """
        self.config = config
        self.relationship_config = config.get('knowledge_graph', {}).get('relationship_mapping', {})
        
        # Define relationship patterns for survival/prepper domain
        self.relationship_patterns = self._load_relationship_patterns()
        
        # Define entity type compatibility for relationships
        self.entity_compatibility = self._load_entity_compatibility()
        
        # Define relationship types and their descriptions
        self.relationship_types = {
            'USES': 'Entity A uses Entity B',
            'REQUIRES': 'Entity A requires Entity B',
            'LOCATED_IN': 'Entity A is located in Entity B',
            'PART_OF': 'Entity A is part of Entity B',
            'SIMILAR_TO': 'Entity A is similar to Entity B',
            'OPPOSITE_OF': 'Entity A is opposite of Entity B',
            'CAUSES': 'Entity A causes Entity B',
            'TREATS': 'Entity A treats Entity B',
            'DANGEROUS_FOR': 'Entity A is dangerous for Entity B',
            'SAFE_FOR': 'Entity A is safe for Entity B',
            'FOUND_IN': 'Entity A is found in Entity B',
            'PRODUCES': 'Entity A produces Entity B',
            'CONSUMES': 'Entity A consumes Entity B',
            'PROTECTS_FROM': 'Entity A protects from Entity B',
            'INDICATES': 'Entity A indicates Entity B'
        }
        
        logger.info("Relationship mapper initialized successfully")
    
    def _load_relationship_patterns(self) -> Dict[str, List[str]]:
        """Load relationship patterns from configuration."""
        patterns = self.relationship_config.get('patterns', {})
        
        # Add default survival relationship patterns if not specified
        if not patterns:
            patterns = {
                'USES': [
                    r'\b(\w+)\s+(?:uses?|utilizes?|employs?)\s+(\w+)',
                    r'\b(\w+)\s+(?:with|using|via)\s+(\w+)',
                    r'\b(\w+)\s+(?:requires?|needs?)\s+(\w+)'
                ],
                'REQUIRES': [
                    r'\b(\w+)\s+(?:requires?|needs?|demands?)\s+(\w+)',
                    r'\b(\w+)\s+(?:essential|necessary|required)\s+(\w+)'
                ],
                'LOCATED_IN': [
                    r'\b(\w+)\s+(?:in|at|within|inside)\s+(\w+)',
                    r'\b(\w+)\s+(?:found|located|situated)\s+(?:in|at)\s+(\w+)'
                ],
                'PART_OF': [
                    r'\b(\w+)\s+(?:part|component|piece)\s+of\s+(\w+)',
                    r'\b(\w+)\s+(?:belongs?|attaches?)\s+to\s+(\w+)'
                ],
                'TREATS': [
                    r'\b(\w+)\s+(?:treats?|cures?|heals?)\s+(\w+)',
                    r'\b(\w+)\s+(?:medicine|remedy|treatment)\s+for\s+(\w+)'
                ],
                'DANGEROUS_FOR': [
                    r'\b(\w+)\s+(?:dangerous|harmful|toxic|poisonous)\s+(?:for|to)\s+(\w+)',
                    r'\b(\w+)\s+(?:avoid|stay\s+away\s+from)\s+(\w+)'
                ],
                'SAFE_FOR': [
                    r'\b(\w+)\s+(?:safe|harmless|beneficial)\s+(?:for|to)\s+(\w+)',
                    r'\b(\w+)\s+(?:good|healthy)\s+for\s+(\w+)'
                ]
            }
        
        return patterns
    
    def _load_entity_compatibility(self) -> Dict[str, Set[str]]:
        """Load entity type compatibility rules for relationships."""
        compatibility = self.relationship_config.get('entity_compatibility', {})
        
        # Add default compatibility rules if not specified
        if not compatibility:
            compatibility = {
                'USES': {'PERSON', 'SURVIVAL_TECHNIQUE', 'SKILL'},
                'REQUIRES': {'SURVIVAL_TECHNIQUE', 'MEDICAL_PROCEDURE', 'SKILL'},
                'LOCATED_IN': {'LOCATION_TYPE', 'GPE', 'LOC'},
                'PART_OF': {'EQUIPMENT', 'PLANT', 'ANIMAL'},
                'TREATS': {'MEDICAL_PROCEDURE', 'PLANT', 'EQUIPMENT'},
                'DANGEROUS_FOR': {'PLANT', 'ANIMAL', 'EQUIPMENT'},
                'SAFE_FOR': {'PLANT', 'ANIMAL', 'EQUIPMENT'},
                'FOUND_IN': {'PLANT', 'ANIMAL', 'LOCATION_TYPE'},
                'PRODUCES': {'PLANT', 'ANIMAL', 'EQUIPMENT'},
                'CONSUMES': {'ANIMAL', 'PERSON'},
                'PROTECTS_FROM': {'EQUIPMENT', 'MEDICAL_PROCEDURE'},
                'INDICATES': {'PLANT', 'ANIMAL', 'LOCATION_TYPE'}
            }
        
        return compatibility
    
    def map_relationships(self, entities: List[Entity], text: str) -> List[Relationship]:
        """
        Map relationships between entities in the given text.
        
        Args:
            entities: List of extracted entities
            text: Original text containing the entities
            
        Returns:
            List of identified relationships
        """
        if not entities or len(entities) < 2:
            return []
        
        relationships = []
        
        # Extract relationships using pattern matching
        pattern_relationships = self._extract_pattern_relationships(text, entities)
        relationships.extend(pattern_relationships)
        
        # Extract relationships using proximity analysis
        proximity_relationships = self._extract_proximity_relationships(entities, text)
        relationships.extend(proximity_relationships)
        
        # Extract relationships using entity type compatibility
        compatibility_relationships = self._extract_compatibility_relationships(entities)
        relationships.extend(compatibility_relationships)
        
        # Deduplicate relationships
        unique_relationships = self._deduplicate_relationships(relationships)
        
        logger.debug(f"Mapped {len(unique_relationships)} relationships from {len(entities)} entities")
        return unique_relationships
    
    def _extract_pattern_relationships(self, text: str, entities: List[Entity]) -> List[Relationship]:
        """Extract relationships using regex patterns."""
        relationships = []
        
        for rel_type, patterns in self.relationship_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    if len(match.groups()) >= 2:
                        source_text = match.group(1)
                        target_text = match.group(2)
                        
                        # Find corresponding entities
                        source_entity = self._find_entity_by_text(entities, source_text)
                        target_entity = self._find_entity_by_text(entities, target_text)
                        
                        if source_entity and target_entity:
                            relationship = Relationship(
                                source_entity=source_entity,
                                target_entity=target_entity,
                                relationship_type=rel_type,
                                confidence=0.9
                            )
                            relationship.metadata = {
                                'pattern_matched': pattern,
                                'match_text': match.group(0)
                            }
                            relationships.append(relationship)
        
        return relationships
    
    def _extract_proximity_relationships(self, entities: List[Entity], text: str) -> List[Relationship]:
        """Extract relationships based on entity proximity in text."""
        relationships = []
        
        # Sort entities by their position in text
        sorted_entities = sorted(entities, key=lambda e: e.start)
        
        # Look for entities within a certain distance of each other
        max_distance = self.relationship_config.get('max_proximity_distance', 100)
        
        for i, entity1 in enumerate(sorted_entities):
            for j, entity2 in enumerate(sorted_entities[i+1:], i+1):
                distance = entity2.start - entity1.end
                
                if distance <= max_distance:
                    # Check if entities are compatible for relationship
                    rel_type = self._infer_relationship_type(entity1, entity2, distance)
                    
                    if rel_type:
                        relationship = Relationship(
                            source_entity=entity1,
                            target_entity=entity2,
                            relationship_type=rel_type,
                            confidence=0.7  # Lower confidence for proximity-based relationships
                        )
                        relationship.metadata = {
                            'proximity_distance': distance,
                            'inference_method': 'proximity'
                        }
                        relationships.append(relationship)
        
        return relationships
    
    def _extract_compatibility_relationships(self, entities: List[Entity]) -> List[Relationship]:
        """Extract relationships based on entity type compatibility."""
        relationships = []
        
        for entity1 in entities:
            for entity2 in entities:
                if entity1 != entity2:
                    # Check if these entity types are compatible for any relationship
                    for rel_type, compatible_types in self.entity_compatibility.items():
                        if (entity1.label in compatible_types or 
                            entity2.label in compatible_types):
                            
                            # Create a low-confidence relationship
                            relationship = Relationship(
                                source_entity=entity1,
                                target_entity=entity2,
                                relationship_type=rel_type,
                                confidence=0.5  # Very low confidence for compatibility-based relationships
                            )
                            relationship.metadata = {
                                'inference_method': 'compatibility',
                                'entity1_type': entity1.label,
                                'entity2_type': entity2.label
                            }
                            relationships.append(relationship)
        
        return relationships
    
    def _find_entity_by_text(self, entities: List[Entity], text: str) -> Optional[Entity]:
        """Find an entity by its text (case-insensitive)."""
        text_lower = text.lower()
        
        for entity in entities:
            if entity.text.lower() == text_lower:
                return entity
            # Also check if the entity text contains the target text
            elif text_lower in entity.text.lower():
                return entity
        
        return None
    
    def _infer_relationship_type(self, entity1: Entity, entity2: Entity, distance: int) -> Optional[str]:
        """Infer relationship type based on entity types and proximity."""
        # Simple heuristics for relationship inference
        if entity1.label == 'PERSON' and entity2.label in {'EQUIPMENT', 'SURVIVAL_TECHNIQUE'}:
            return 'USES'
        elif entity1.label == 'SURVIVAL_TECHNIQUE' and entity2.label == 'EQUIPMENT':
            return 'REQUIRES'
        elif entity1.label == 'PLANT' and entity2.label == 'LOCATION_TYPE':
            return 'FOUND_IN'
        elif entity1.label == 'MEDICAL_PROCEDURE' and entity2.label in {'PERSON', 'ANIMAL'}:
            return 'TREATS'
        
        return None
    
    def _deduplicate_relationships(self, relationships: List[Relationship]) -> List[Relationship]:
        """Remove duplicate relationships, keeping the one with highest confidence."""
        relationship_dict = {}
        
        for rel in relationships:
            key = (rel.source_entity.text.lower(), 
                   rel.target_entity.text.lower(), 
                   rel.relationship_type)
            
            if key not in relationship_dict or rel.confidence > relationship_dict[key].confidence:
                relationship_dict[key] = rel
        
        return list(relationship_dict.values())
    
    def map_relationships_batch(self, entity_lists: List[List[Entity]], texts: List[str]) -> List[List[Relationship]]:
        """
        Map relationships for multiple texts in batch.
        
        Args:
            entity_lists: List of entity lists, one per text
            texts: List of input texts
            
        Returns:
            List of relationship lists, one per text
        """
        results = []
        
        for entities, text in zip(entity_lists, texts):
            relationships = self.map_relationships(entities, text)
            results.append(relationships)
        
        return results
    
    def get_relationship_statistics(self, relationships: List[Relationship]) -> Dict:
        """Get statistics about mapped relationships."""
        if not relationships:
            return {}
        
        stats = {
            'total_relationships': len(relationships),
            'unique_relationships': len(set(relationships)),
            'type_distribution': defaultdict(int),
            'confidence_stats': {
                'min': min(r.confidence for r in relationships),
                'max': max(r.confidence for r in relationships),
                'avg': sum(r.confidence for r in relationships) / len(relationships)
            },
            'entity_pairs': defaultdict(int)
        }
        
        for rel in relationships:
            stats['type_distribution'][rel.relationship_type] += 1
            pair_key = f"{rel.source_entity.label}->{rel.target_entity.label}"
            stats['entity_pairs'][pair_key] += 1
        
        return dict(stats)
    
    def filter_relationships_by_type(self, relationships: List[Relationship], types: Set[str]) -> List[Relationship]:
        """Filter relationships by their types."""
        return [r for r in relationships if r.relationship_type in types]
    
    def filter_relationships_by_confidence(self, relationships: List[Relationship], min_confidence: float) -> List[Relationship]:
        """Filter relationships by minimum confidence threshold."""
        return [r for r in relationships if r.confidence >= min_confidence]
    
    def get_relationships_for_entity(self, relationships: List[Relationship], entity: Entity) -> List[Relationship]:
        """Get all relationships involving a specific entity."""
        return [r for r in relationships if r.source_entity == entity or r.target_entity == entity]




