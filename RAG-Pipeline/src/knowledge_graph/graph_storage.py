"""
Graph storage module for knowledge graph management.

This module provides graph storage functionality using networkx for local storage
and querying of entity-relationship graphs.
"""

import logging
import json
import pickle
from typing import List, Dict, Optional, Set, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict
import networkx as nx
from pathlib import Path

from .entity_extractor import Entity
from .relationship_mapper import Relationship

logger = logging.getLogger(__name__)

@dataclass
class GraphQuery:
    """Represents a graph query with its results."""
    query_type: str
    parameters: Dict
    results: List[Any] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

class GraphStorage:
    """
    Stores and queries knowledge graphs using networkx.
    
    Provides efficient storage, querying, and analysis of entity-relationship graphs
    with support for complex graph operations and path finding.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the graph storage.
        
        Args:
            config: Configuration dictionary with graph storage settings
        """
        self.config = config
        self.graph_config = config.get('knowledge_graph', {}).get('graph_storage', {})
        
        # Initialize networkx graph
        self.graph = nx.MultiDiGraph()
        
        # Entity and relationship storage
        self.entities: Dict[str, Entity] = {}
        self.relationships: List[Relationship] = []
        
        # Graph metadata
        self.metadata = {
            'num_entities': 0,
            'num_relationships': 0,
            'entity_types': set(),
            'relationship_types': set(),
            'created_at': None,
            'last_updated': None
        }
        
        # Load existing graph if specified
        graph_path = self.graph_config.get('graph_path')
        if graph_path:
            self.load_graph(graph_path)
        
        logger.info("Graph storage initialized successfully")
    
    def add_entities(self, entities: List[Entity]) -> None:
        """
        Add entities to the graph.
        
        Args:
            entities: List of entities to add
        """
        for entity in entities:
            self.add_entity(entity)
    
    def add_entity(self, entity: Entity) -> None:
        """
        Add a single entity to the graph.
        
        Args:
            entity: Entity to add
        """
        # Create unique node ID
        node_id = self._create_node_id(entity)
        
        # Add node to graph
        self.graph.add_node(node_id, 
                           text=entity.text,
                           label=entity.label,
                           confidence=entity.confidence,
                           metadata=entity.metadata)
        
        # Store entity reference
        self.entities[node_id] = entity
        
        # Update metadata
        self.metadata['num_entities'] += 1
        self.metadata['entity_types'].add(entity.label)
        
        logger.debug(f"Added entity: {entity.text} ({entity.label})")
    
    def add_relationships(self, relationships: List[Relationship]) -> None:
        """
        Add relationships to the graph.
        
        Args:
            relationships: List of relationships to add
        """
        for relationship in relationships:
            self.add_relationship(relationship)
    
    def add_relationship(self, relationship: Relationship) -> None:
        """
        Add a single relationship to the graph.
        
        Args:
            relationship: Relationship to add
        """
        # Get node IDs for source and target entities
        source_id = self._create_node_id(relationship.source_entity)
        target_id = self._create_node_id(relationship.target_entity)
        
        # Ensure both entities exist in the graph
        if source_id not in self.entities:
            self.add_entity(relationship.source_entity)
        if target_id not in self.entities:
            self.add_entity(relationship.target_entity)
        
        # Add edge to graph
        self.graph.add_edge(source_id, target_id,
                           relationship_type=relationship.relationship_type,
                           confidence=relationship.confidence,
                           metadata=relationship.metadata)
        
        # Store relationship reference
        self.relationships.append(relationship)
        
        # Update metadata
        self.metadata['num_relationships'] += 1
        self.metadata['relationship_types'].add(relationship.relationship_type)
        
        logger.debug(f"Added relationship: {relationship.source_entity.text} "
                    f"--{relationship.relationship_type}--> {relationship.target_entity.text}")
    
    def _create_node_id(self, entity: Entity) -> str:
        """Create a unique node ID for an entity."""
        return f"{entity.label}:{entity.text.lower().replace(' ', '_')}"
    
    def query_entities(self, query_params: Dict) -> List[Entity]:
        """
        Query entities based on various criteria.
        
        Args:
            query_params: Dictionary with query parameters
                - text: Exact text match
                - label: Entity label filter
                - confidence_min: Minimum confidence threshold
                - limit: Maximum number of results
                
        Returns:
            List of matching entities
        """
        results = []
        
        for node_id, node_data in self.graph.nodes(data=True):
            entity = self.entities.get(node_id)
            if not entity:
                continue
            
            # Apply filters
            if 'text' in query_params and entity.text.lower() != query_params['text'].lower():
                continue
            
            if 'label' in query_params and entity.label != query_params['label']:
                continue
            
            if 'confidence_min' in query_params and entity.confidence < query_params['confidence_min']:
                continue
            
            results.append(entity)
            
            # Apply limit
            if 'limit' in query_params and len(results) >= query_params['limit']:
                break
        
        return results
    
    def query_relationships(self, query_params: Dict) -> List[Relationship]:
        """
        Query relationships based on various criteria.
        
        Args:
            query_params: Dictionary with query parameters
                - source_entity: Source entity text
                - target_entity: Target entity text
                - relationship_type: Relationship type filter
                - confidence_min: Minimum confidence threshold
                - limit: Maximum number of results
                
        Returns:
            List of matching relationships
        """
        results = []
        
        for relationship in self.relationships:
            # Apply filters
            if 'source_entity' in query_params:
                if relationship.source_entity.text.lower() != query_params['source_entity'].lower():
                    continue
            
            if 'target_entity' in query_params:
                if relationship.target_entity.text.lower() != query_params['target_entity'].lower():
                    continue
            
            if 'relationship_type' in query_params:
                if relationship.relationship_type != query_params['relationship_type']:
                    continue
            
            if 'confidence_min' in query_params:
                if relationship.confidence < query_params['confidence_min']:
                    continue
            
            results.append(relationship)
            
            # Apply limit
            if 'limit' in query_params and len(results) >= query_params['limit']:
                break
        
        return results
    
    def find_paths(self, source_entity: Entity, target_entity: Entity, 
                   max_paths: int = 5, max_length: int = 5) -> List[List[Entity]]:
        """
        Find paths between two entities in the graph.
        
        Args:
            source_entity: Starting entity
            target_entity: Target entity
            max_paths: Maximum number of paths to return
            max_length: Maximum path length
            
        Returns:
            List of entity paths
        """
        source_id = self._create_node_id(source_entity)
        target_id = self._create_node_id(target_entity)
        
        if source_id not in self.graph or target_id not in self.graph:
            return []
        
        try:
            # Find all simple paths
            paths = list(nx.all_simple_paths(self.graph, source_id, target_id, cutoff=max_length))
            
            # Convert node IDs back to entities
            entity_paths = []
            for path in paths[:max_paths]:
                entity_path = []
                for node_id in path:
                    entity = self.entities.get(node_id)
                    if entity:
                        entity_path.append(entity)
                if entity_path:
                    entity_paths.append(entity_path)
            
            return entity_paths
            
        except nx.NetworkXNoPath:
            return []
    
    def get_entity_neighbors(self, entity: Entity, relationship_types: Optional[Set[str]] = None) -> List[Tuple[Entity, str]]:
        """
        Get neighboring entities connected to the given entity.
        
        Args:
            entity: Entity to find neighbors for
            relationship_types: Optional filter for relationship types
            
        Returns:
            List of (neighbor_entity, relationship_type) tuples
        """
        node_id = self._create_node_id(entity)
        
        if node_id not in self.graph:
            return []
        
        neighbors = []
        
        # Get outgoing edges
        for neighbor_id, edge_data in self.graph[node_id].items():
            for edge_key, edge_attrs in edge_data.items():
                rel_type = edge_attrs.get('relationship_type')
                
                if relationship_types and rel_type not in relationship_types:
                    continue
                
                neighbor_entity = self.entities.get(neighbor_id)
                if neighbor_entity:
                    neighbors.append((neighbor_entity, rel_type))
        
        # Get incoming edges
        for predecessor_id in self.graph.predecessors(node_id):
            edge_data = self.graph.get_edge_data(predecessor_id, node_id)
            for edge_key, edge_attrs in edge_data.items():
                rel_type = edge_attrs.get('relationship_type')
                
                if relationship_types and rel_type not in relationship_types:
                    continue
                
                neighbor_entity = self.entities.get(predecessor_id)
                if neighbor_entity:
                    neighbors.append((neighbor_entity, rel_type))
        
        return neighbors
    
    def get_subgraph(self, entities: List[Entity], include_neighbors: bool = True, 
                     neighbor_depth: int = 1) -> 'GraphStorage':
        """
        Create a subgraph containing the specified entities and their neighbors.
        
        Args:
            entities: List of entities to include
            include_neighbors: Whether to include neighboring entities
            neighbor_depth: How many levels of neighbors to include
            
        Returns:
            New GraphStorage instance with the subgraph
        """
        subgraph = GraphStorage(self.config)
        
        # Add specified entities
        for entity in entities:
            subgraph.add_entity(entity)
        
        if include_neighbors:
            # Add neighbors at specified depth
            current_entities = set(entities)
            for depth in range(neighbor_depth):
                new_entities = set()
                for entity in current_entities:
                    neighbors = self.get_entity_neighbors(entity)
                    for neighbor_entity, _ in neighbors:
                        if neighbor_entity not in subgraph.entities.values():
                            subgraph.add_entity(neighbor_entity)
                            new_entities.add(neighbor_entity)
                current_entities = new_entities
        
        # Add relationships between entities in subgraph
        for relationship in self.relationships:
            source_in_subgraph = relationship.source_entity in subgraph.entities.values()
            target_in_subgraph = relationship.target_entity in subgraph.entities.values()
            
            if source_in_subgraph and target_in_subgraph:
                subgraph.add_relationship(relationship)
        
        return subgraph
    
    def get_graph_statistics(self) -> Dict:
        """Get comprehensive statistics about the graph."""
        stats = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'num_entities': len(self.entities),
            'num_relationships': len(self.relationships),
            'entity_type_distribution': defaultdict(int),
            'relationship_type_distribution': defaultdict(int),
            'graph_density': nx.density(self.graph),
            'is_connected': nx.is_weakly_connected(self.graph),
            'num_connected_components': nx.number_weakly_connected_components(self.graph),
            'metadata': self.metadata.copy()
        }
        
        # Try to calculate clustering coefficient (may not work for multigraphs)
        try:
            stats['average_clustering'] = nx.average_clustering(self.graph)
        except nx.NetworkXNotImplemented:
            stats['average_clustering'] = None
        
        # Entity type distribution
        for entity in self.entities.values():
            stats['entity_type_distribution'][entity.label] += 1
        
        # Relationship type distribution
        for relationship in self.relationships:
            stats['relationship_type_distribution'][relationship.relationship_type] += 1
        
        return dict(stats)
    
    def save_graph(self, file_path: str, format: str = 'pickle') -> None:
        """
        Save the graph to a file.
        
        Args:
            file_path: Path to save the graph
            format: File format ('pickle', 'json', or 'graphml')
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            if format == 'pickle':
                # Save complete graph data
                graph_data = {
                    'graph': self.graph,
                    'entities': self.entities,
                    'relationships': self.relationships,
                    'metadata': self.metadata
                }
                with open(file_path, 'wb') as f:
                    pickle.dump(graph_data, f)
            
            elif format == 'json':
                # Save as JSON (entities and relationships only)
                graph_data = {
                    'entities': [
                        {
                            'text': entity.text,
                            'label': entity.label,
                            'confidence': entity.confidence,
                            'metadata': entity.metadata
                        }
                        for entity in self.entities.values()
                    ],
                    'relationships': [
                        {
                            'source_entity': {
                                'text': rel.source_entity.text,
                                'label': rel.source_entity.label
                            },
                            'target_entity': {
                                'text': rel.target_entity.text,
                                'label': rel.target_entity.label
                            },
                            'relationship_type': rel.relationship_type,
                            'confidence': rel.confidence,
                            'metadata': rel.metadata
                        }
                        for rel in self.relationships
                    ],
                    'metadata': self.metadata
                }
                with open(file_path, 'w') as f:
                    json.dump(graph_data, f, indent=2, default=str)
            
            elif format == 'graphml':
                # Save as GraphML for external tools
                nx.write_graphml(self.graph, file_path)
            
            logger.info(f"Graph saved to {file_path} in {format} format")
            
        except Exception as e:
            logger.error(f"Error saving graph: {e}")
            raise
    
    def load_graph(self, file_path: str, format: str = 'pickle') -> None:
        """
        Load the graph from a file.
        
        Args:
            file_path: Path to load the graph from
            format: File format ('pickle', 'json', or 'graphml')
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            logger.warning(f"Graph file {file_path} does not exist")
            return
        
        try:
            if format == 'pickle':
                with open(file_path, 'rb') as f:
                    graph_data = pickle.load(f)
                
                self.graph = graph_data['graph']
                self.entities = graph_data['entities']
                self.relationships = graph_data['relationships']
                self.metadata = graph_data['metadata']
            
            elif format == 'json':
                with open(file_path, 'r') as f:
                    graph_data = json.load(f)
                
                # Reconstruct entities and relationships
                self.entities = {}
                self.relationships = []
                
                # Load entities
                for entity_data in graph_data['entities']:
                    entity = Entity(
                        text=entity_data['text'],
                        label=entity_data['label'],
                        start=0,  # Not preserved in JSON
                        end=0,    # Not preserved in JSON
                        confidence=entity_data['confidence'],
                        metadata=entity_data['metadata']
                    )
                    node_id = self._create_node_id(entity)
                    self.entities[node_id] = entity
                
                # Load relationships
                for rel_data in graph_data['relationships']:
                    source_entity = self._find_entity_by_text(
                        list(self.entities.values()),
                        rel_data['source_entity']['text']
                    )
                    target_entity = self._find_entity_by_text(
                        list(self.entities.values()),
                        rel_data['target_entity']['text']
                    )
                    
                    if source_entity and target_entity:
                        relationship = Relationship(
                            source_entity=source_entity,
                            target_entity=target_entity,
                            relationship_type=rel_data['relationship_type'],
                            confidence=rel_data['confidence'],
                            metadata=rel_data['metadata']
                        )
                        self.relationships.append(relationship)
                
                self.metadata = graph_data['metadata']
                
                # Reconstruct graph
                self._reconstruct_graph()
            
            elif format == 'graphml':
                self.graph = nx.read_graphml(file_path)
                # Note: GraphML doesn't preserve all metadata, so this is limited
            
            logger.info(f"Graph loaded from {file_path} in {format} format")
            
        except Exception as e:
            logger.error(f"Error loading graph: {e}")
            raise
    
    def _find_entity_by_text(self, entities: List[Entity], text: str) -> Optional[Entity]:
        """Find an entity by its text."""
        for entity in entities:
            if entity.text.lower() == text.lower():
                return entity
        return None
    
    def _reconstruct_graph(self):
        """Reconstruct the networkx graph from entities and relationships."""
        self.graph = nx.MultiDiGraph()
        
        # Add nodes
        for node_id, entity in self.entities.items():
            self.graph.add_node(node_id,
                               text=entity.text,
                               label=entity.label,
                               confidence=entity.confidence,
                               metadata=entity.metadata)
        
        # Add edges
        for relationship in self.relationships:
            source_id = self._create_node_id(relationship.source_entity)
            target_id = self._create_node_id(relationship.target_entity)
            
            self.graph.add_edge(source_id, target_id,
                               relationship_type=relationship.relationship_type,
                               confidence=relationship.confidence,
                               metadata=relationship.metadata)
    
    def clear_graph(self) -> None:
        """Clear all data from the graph."""
        self.graph.clear()
        self.entities.clear()
        self.relationships.clear()
        self.metadata = {
            'num_entities': 0,
            'num_relationships': 0,
            'entity_types': set(),
            'relationship_types': set(),
            'created_at': None,
            'last_updated': None
        }
        logger.info("Graph cleared")
