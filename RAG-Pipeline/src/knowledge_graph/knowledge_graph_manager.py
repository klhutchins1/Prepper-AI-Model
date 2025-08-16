"""
Knowledge Graph Manager for orchestrating entity extraction, relationship mapping, and graph storage.

This module provides a unified interface for building, querying, and managing knowledge graphs
from text documents with a focus on survival and prepper content.
"""

import logging
from typing import List, Dict, Optional, Set, Tuple, Any
from pathlib import Path
import json

from .entity_extractor import EntityExtractor, Entity
from .relationship_mapper import RelationshipMapper, Relationship
from .graph_storage import GraphStorage, GraphQuery

logger = logging.getLogger(__name__)

class KnowledgeGraphManager:
    """
    Main orchestrator for knowledge graph operations.
    
    Provides a unified interface for building knowledge graphs from text documents,
    extracting entities and relationships, and querying the resulting graph.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the knowledge graph manager.
        
        Args:
            config: Configuration dictionary with knowledge graph settings
        """
        self.config = config
        self.kg_config = config.get('knowledge_graph', {})
        
        # Initialize components
        self.entity_extractor = EntityExtractor(config)
        self.relationship_mapper = RelationshipMapper(config)
        self.graph_storage = GraphStorage(config)
        
        logger.info("Knowledge Graph Manager initialized successfully")
    
    def build_graph_from_texts(self, texts: List[str], text_ids: Optional[List[str]] = None) -> Dict:
        """
        Build a knowledge graph from a list of texts.
        
        Args:
            texts: List of input texts
            text_ids: Optional list of text identifiers
            
        Returns:
            Dictionary with build statistics
        """
        if not texts:
            logger.warning("No texts provided for graph building")
            return {}
        
        logger.info(f"Building knowledge graph from {len(texts)} texts")
        
        # Extract entities from all texts
        logger.info("Extracting entities...")
        entity_lists = self.entity_extractor.extract_entities_batch(texts)
        
        # Map relationships for each text
        logger.info("Mapping relationships...")
        relationship_lists = self.relationship_mapper.map_relationships_batch(entity_lists, texts)
        
        # Add entities and relationships to graph
        logger.info("Adding entities and relationships to graph...")
        total_entities = 0
        total_relationships = 0
        
        for i, (entities, relationships) in enumerate(zip(entity_lists, relationship_lists)):
            # Add entities
            self.graph_storage.add_entities(entities)
            total_entities += len(entities)
            
            # Add relationships
            self.graph_storage.add_relationships(relationships)
            total_relationships += len(relationships)
            
            # Log progress
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(texts)} texts")
        
        # Get final statistics
        stats = self.get_graph_statistics()
        stats['build_summary'] = {
            'texts_processed': len(texts),
            'entities_extracted': total_entities,
            'relationships_mapped': total_relationships
        }
        
        logger.info(f"Knowledge graph built successfully: {total_entities} entities, {total_relationships} relationships")
        return stats
    
    def build_graph_from_documents(self, documents: List[Dict]) -> Dict:
        """
        Build a knowledge graph from structured documents.
        
        Args:
            documents: List of document dictionaries with 'text' and optional 'metadata' keys
            
        Returns:
            Dictionary with build statistics
        """
        texts = [doc['text'] for doc in documents]
        text_ids = [doc.get('id', f'doc_{i}') for i, doc in enumerate(documents)]
        
        return self.build_graph_from_texts(texts, text_ids)
    
    def query_entities(self, query_params: Dict) -> List[Entity]:
        """
        Query entities in the knowledge graph.
        
        Args:
            query_params: Query parameters for entity filtering
            
        Returns:
            List of matching entities
        """
        return self.graph_storage.query_entities(query_params)
    
    def query_relationships(self, query_params: Dict) -> List[Relationship]:
        """
        Query relationships in the knowledge graph.
        
        Args:
            query_params: Query parameters for relationship filtering
            
        Returns:
            List of matching relationships
        """
        return self.graph_storage.query_relationships(query_params)
    
    def find_entity_paths(self, source_entity: Entity, target_entity: Entity, 
                         max_paths: int = 5, max_length: int = 5) -> List[List[Entity]]:
        """
        Find paths between two entities in the knowledge graph.
        
        Args:
            source_entity: Starting entity
            target_entity: Target entity
            max_paths: Maximum number of paths to return
            max_length: Maximum path length
            
        Returns:
            List of entity paths
        """
        return self.graph_storage.find_paths(source_entity, target_entity, max_paths, max_length)
    
    def get_entity_neighbors(self, entity: Entity, relationship_types: Optional[Set[str]] = None) -> List[Tuple[Entity, str]]:
        """
        Get neighboring entities connected to the given entity.
        
        Args:
            entity: Entity to find neighbors for
            relationship_types: Optional filter for relationship types
            
        Returns:
            List of (neighbor_entity, relationship_type) tuples
        """
        return self.graph_storage.get_entity_neighbors(entity, relationship_types)
    
    def get_subgraph(self, entities: List[Entity], include_neighbors: bool = True, 
                     neighbor_depth: int = 1) -> 'KnowledgeGraphManager':
        """
        Create a subgraph containing the specified entities and their neighbors.
        
        Args:
            entities: List of entities to include
            include_neighbors: Whether to include neighboring entities
            neighbor_depth: How many levels of neighbors to include
            
        Returns:
            New KnowledgeGraphManager instance with the subgraph
        """
        subgraph_storage = self.graph_storage.get_subgraph(entities, include_neighbors, neighbor_depth)
        
        # Create new manager with subgraph
        subgraph_manager = KnowledgeGraphManager(self.config)
        subgraph_manager.graph_storage = subgraph_storage
        
        return subgraph_manager
    
    def search_entities_by_text(self, text: str, limit: int = 10) -> List[Entity]:
        """
        Search for entities by text similarity.
        
        Args:
            text: Text to search for
            limit: Maximum number of results
            
        Returns:
            List of matching entities
        """
        # Simple text-based search (can be enhanced with fuzzy matching)
        query_params = {'text': text, 'limit': limit}
        return self.query_entities(query_params)
    
    def search_entities_by_type(self, entity_type: str, limit: int = 50) -> List[Entity]:
        """
        Search for entities by their type/label.
        
        Args:
            entity_type: Entity type to search for
            limit: Maximum number of results
            
        Returns:
            List of matching entities
        """
        query_params = {'label': entity_type, 'limit': limit}
        return self.query_entities(query_params)
    
    def get_related_entities(self, entity: Entity, relationship_types: Optional[Set[str]] = None, 
                           max_depth: int = 2) -> List[Entity]:
        """
        Get entities related to the given entity through relationships.
        
        Args:
            entity: Starting entity
            relationship_types: Optional filter for relationship types
            max_depth: Maximum depth to traverse
            
        Returns:
            List of related entities
        """
        related_entities = set()
        current_entities = {entity}
        
        for depth in range(max_depth):
            new_entities = set()
            for current_entity in current_entities:
                neighbors = self.get_entity_neighbors(current_entity, relationship_types)
                for neighbor_entity, _ in neighbors:
                    if neighbor_entity not in related_entities:
                        related_entities.add(neighbor_entity)
                        new_entities.add(neighbor_entity)
            current_entities = new_entities
        
        return list(related_entities)
    
    def get_graph_statistics(self) -> Dict:
        """Get comprehensive statistics about the knowledge graph."""
        stats = self.graph_storage.get_graph_statistics()
        
        # Add entity extraction statistics
        if hasattr(self.entity_extractor, 'get_entity_statistics'):
            all_entities = list(self.graph_storage.entities.values())
            entity_stats = self.entity_extractor.get_entity_statistics(all_entities)
            stats['entity_extraction'] = entity_stats
        
        # Add relationship mapping statistics
        if hasattr(self.relationship_mapper, 'get_relationship_statistics'):
            rel_stats = self.relationship_mapper.get_relationship_statistics(self.graph_storage.relationships)
            stats['relationship_mapping'] = rel_stats
        
        return stats
    
    def save_graph(self, file_path: str, format: str = 'pickle') -> None:
        """
        Save the knowledge graph to a file.
        
        Args:
            file_path: Path to save the graph
            format: File format ('pickle', 'json', or 'graphml')
        """
        self.graph_storage.save_graph(file_path, format)
    
    def load_graph(self, file_path: str, format: str = 'pickle') -> None:
        """
        Load the knowledge graph from a file.
        
        Args:
            file_path: Path to load the graph from
            format: File format ('pickle', 'json', or 'graphml')
        """
        self.graph_storage.load_graph(file_path, format)
    
    def export_graph_visualization(self, output_path: str, format: str = 'json') -> None:
        """
        Export the graph for visualization tools.
        
        Args:
            output_path: Path to save the visualization data
            format: Export format ('json', 'graphml', 'gexf')
        """
        if format == 'json':
            # Export as JSON for web-based visualizations
            graph_data = {
                'nodes': [],
                'edges': [],
                'metadata': self.get_graph_statistics()
            }
            
            # Add nodes
            for node_id, entity in self.graph_storage.entities.items():
                graph_data['nodes'].append({
                    'id': node_id,
                    'text': entity.text,
                    'label': entity.label,
                    'confidence': entity.confidence,
                    'metadata': entity.metadata
                })
            
            # Add edges
            for relationship in self.graph_storage.relationships:
                source_id = self.graph_storage._create_node_id(relationship.source_entity)
                target_id = self.graph_storage._create_node_id(relationship.target_entity)
                
                graph_data['edges'].append({
                    'source': source_id,
                    'target': target_id,
                    'relationship_type': relationship.relationship_type,
                    'confidence': relationship.confidence,
                    'metadata': relationship.metadata
                })
            
            with open(output_path, 'w') as f:
                json.dump(graph_data, f, indent=2, default=str)
        
        elif format in ['graphml', 'gexf']:
            # Use networkx export functions
            if format == 'graphml':
                import networkx as nx
                nx.write_graphml(self.graph_storage.graph, output_path)
            elif format == 'gexf':
                import networkx as nx
                nx.write_gexf(self.graph_storage.graph, output_path)
        
        logger.info(f"Graph visualization exported to {output_path} in {format} format")
    
    def clear_graph(self) -> None:
        """Clear all data from the knowledge graph."""
        self.graph_storage.clear_graph()
        logger.info("Knowledge graph cleared")
    
    def get_entity_recommendations(self, query_entity: Entity, limit: int = 10) -> List[Tuple[Entity, float]]:
        """
        Get entity recommendations based on graph connectivity.
        
        Args:
            query_entity: Entity to get recommendations for
            limit: Maximum number of recommendations
            
        Returns:
            List of (entity, score) tuples
        """
        # Get related entities
        related_entities = self.get_related_entities(query_entity, max_depth=2)
        
        # Score entities based on connectivity and relationship strength
        scored_entities = []
        for entity in related_entities:
            if entity == query_entity:
                continue
            
            # Calculate score based on relationship strength and connectivity
            neighbors = self.get_entity_neighbors(entity)
            score = len(neighbors) * 0.1  # Base score from connectivity
            
            # Boost score for entities with strong relationships to query entity
            query_neighbors = self.get_entity_neighbors(query_entity)
            for neighbor_entity, rel_type in query_neighbors:
                if neighbor_entity == entity:
                    score += 1.0  # Direct relationship boost
            
            scored_entities.append((entity, score))
        
        # Sort by score and return top results
        scored_entities.sort(key=lambda x: x[1], reverse=True)
        return scored_entities[:limit]
    
    def analyze_entity_centrality(self, entity: Entity) -> Dict:
        """
        Analyze the centrality of an entity in the knowledge graph.
        
        Args:
            entity: Entity to analyze
            
        Returns:
            Dictionary with centrality metrics
        """
        node_id = self.graph_storage._create_node_id(entity)
        
        if node_id not in self.graph_storage.graph:
            return {}
        
        try:
            import networkx as nx
            
            # Calculate various centrality measures (handle multigraph limitations)
            centrality_metrics = {}
            
            try:
                centrality_metrics['degree_centrality'] = nx.degree_centrality(self.graph_storage.graph).get(node_id, 0)
            except nx.NetworkXNotImplemented:
                centrality_metrics['degree_centrality'] = None
            
            try:
                centrality_metrics['betweenness_centrality'] = nx.betweenness_centrality(self.graph_storage.graph).get(node_id, 0)
            except nx.NetworkXNotImplemented:
                centrality_metrics['betweenness_centrality'] = None
            
            try:
                centrality_metrics['closeness_centrality'] = nx.closeness_centrality(self.graph_storage.graph).get(node_id, 0)
            except nx.NetworkXNotImplemented:
                centrality_metrics['closeness_centrality'] = None
            
            try:
                centrality_metrics['eigenvector_centrality'] = nx.eigenvector_centrality_numpy(self.graph_storage.graph).get(node_id, 0)
            except (nx.NetworkXNotImplemented, nx.NetworkXError):
                centrality_metrics['eigenvector_centrality'] = None
            
            # Add local metrics
            neighbors = self.get_entity_neighbors(entity)
            centrality_metrics.update({
                'num_neighbors': len(neighbors),
                'num_incoming': len([n for n in neighbors if n[1].startswith('INCOMING')]),
                'num_outgoing': len([n for n in neighbors if n[1].startswith('OUTGOING')])
            })
            
            return centrality_metrics
            
        except Exception as e:
            logger.warning(f"Could not calculate centrality metrics: {e}")
            return {}
