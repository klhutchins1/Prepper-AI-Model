import sys
from pathlib import Path

# Add core to path
sys.path.append(str(Path(__file__).parent.parent.parent / "core"))

import json
import logging
import time
import asyncio
from typing import List, Dict, Optional, Any, Union, Callable
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum

# Import core infrastructure
from utils.config_manager import ConfigManager
from utils.path_manager import PathManager
from utils.logging_config import LoggingConfig
from utils.exceptions import ConfigurationError, ProcessingError, ValidationError
from interfaces.base_pipeline import BasePipeline

# Import component pipelines
sys.path.append(str(Path(__file__).parent.parent.parent / "Process-Books" / "src"))
sys.path.append(str(Path(__file__).parent.parent.parent / "RAG-Pipeline" / "src"))
sys.path.append(str(Path(__file__).parent.parent.parent / "Inference-Engine" / "src"))

from process_books_simple import SimpleProcessBooksPipeline, ProcessingRequest, ProcessingResponse
from rag_pipeline_updated import RAGPipeline
from inference_engine_simple import SimpleInferenceEngine, GenerationRequest, GenerationResponse


class WorkflowStatus(Enum):
    """Workflow execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(Enum):
    """Step execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class WorkflowStep:
    """Represents a step in a workflow."""
    name: str
    component: str
    method: str
    required: bool = True
    timeout_seconds: int = 300
    status: StepStatus = StepStatus.PENDING
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    result: Optional[Any] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowExecution:
    """Represents a workflow execution."""
    workflow_name: str
    workflow_id: str
    status: WorkflowStatus = WorkflowStatus.PENDING
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    steps: List[WorkflowStep] = field(default_factory=list)
    results: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestrationRequest:
    """Represents an orchestration request."""
    workflow_name: str
    input_data: Dict[str, Any]
    parameters: Dict[str, Any] = field(default_factory=dict)
    timeout_seconds: Optional[int] = None
    priority: int = 1


@dataclass
class OrchestrationResponse:
    """Represents an orchestration response."""
    success: bool
    workflow_id: str
    workflow_name: str
    execution_time: float
    results: Dict[str, Any]
    errors: List[str]
    warnings: List[str]
    metadata: Dict[str, Any]


class OrchestrationEngine(BasePipeline):
    """Main orchestration engine that coordinates all components and manages workflows."""
    
    def __init__(self, config_name: str = "orchestration_config"):
        """
        Initialize the orchestration engine using core infrastructure.
        
        Args:
            config_name: Name of the configuration file to load
        """
        # Initialize core infrastructure
        self.config_manager = ConfigManager()
        self.path_manager = PathManager()
        self.logging_config = LoggingConfig()
        
        # Load configuration using core infrastructure
        try:
            self.config = self.config_manager.load_config(config_name)
        except Exception as e:
            raise ConfigurationError(f"Failed to load configuration '{config_name}': {e}")
        
        # Setup logging using core infrastructure
        self.logger = self.logging_config.setup_component_logging("orchestration_engine", self.config)
        
        # Initialize core infrastructure first
        super().__init__(self.config)
        
        # Initialize orchestration components
        self._initialize_components()
        
        # Workflow execution tracking
        self.active_workflows: Dict[str, WorkflowExecution] = {}
        self.completed_workflows: Dict[str, WorkflowExecution] = {}
        self.workflow_counter = 0
        
        self.logger.info("Orchestration Engine initialized successfully using core infrastructure")
    
    def _initialize_components(self):
        """Initialize orchestration-specific components."""
        try:
            # Initialize component pipelines
            self.components = {}
            
            # Process-Books component
            if self.config.get('components', {}).get('process_books', {}).get('enabled', True):
                try:
                    self.components['process_books'] = SimpleProcessBooksPipeline()
                    self.logger.info("Process-Books component initialized")
                except Exception as e:
                    self.logger.warning(f"Failed to initialize Process-Books component: {e}")
            
            # RAG-Pipeline component
            if self.config.get('components', {}).get('rag_pipeline', {}).get('enabled', True):
                try:
                    self.components['rag_pipeline'] = RAGPipeline()
                    self.logger.info("RAG-Pipeline component initialized")
                except Exception as e:
                    self.logger.warning(f"Failed to initialize RAG-Pipeline component: {e}")
            
            # Inference-Engine component
            if self.config.get('components', {}).get('inference_engine', {}).get('enabled', True):
                try:
                    self.components['inference_engine'] = SimpleInferenceEngine()
                    self.logger.info("Inference-Engine component initialized")
                except Exception as e:
                    self.logger.warning(f"Failed to initialize Inference-Engine component: {e}")
            
            # Setup data directories
            self._setup_data_directories()
            
        except Exception as e:
            raise ProcessingError(f"Failed to initialize orchestration components: {e}")
    
    def _setup_data_directories(self):
        """Setup data directories using core path management."""
        try:
            data_flow_config = self.config.get('data_flow', {})
            
            # Create data directories
            directories = [
                'input_directory',
                'processed_directory', 
                'rag_ready_directory',
                'output_directory',
                'temp_directory'
            ]
            
            for dir_key in directories:
                if dir_key in data_flow_config:
                    dir_path = self.path_manager.resolve_path(data_flow_config[dir_key])
                    dir_path.mkdir(parents=True, exist_ok=True)
                    setattr(self, dir_key.replace('_directory', '_dir'), dir_path)
            
            self.logger.info("Data directories setup completed")
            
        except Exception as e:
            raise ProcessingError(f"Failed to setup data directories: {e}")
    
    def initialize(self) -> bool:
        """Initialize the orchestration engine."""
        try:
            self.logger.info("Initializing Orchestration Engine")
            
            # Validate configuration
            if not self.validate():
                raise ValidationError("Configuration validation failed")
            
            # Initialize components
            self._initialize_components()
            
            # Initialize all component pipelines
            for name, component in self.components.items():
                try:
                    if hasattr(component, 'initialize'):
                        component.initialize()
                        self.logger.info(f"Component {name} initialized successfully")
                except Exception as e:
                    self.logger.warning(f"Failed to initialize component {name}: {e}")
            
            self.logger.info("Orchestration Engine initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize orchestration engine: {e}")
            raise ProcessingError(f"Initialization failed: {e}")
    
    def validate(self) -> bool:
        """Validate the orchestration configuration."""
        try:
            # Validate required config sections
            required_sections = ['orchestration', 'components', 'workflows']
            for section in required_sections:
                if section not in self.config:
                    raise ValidationError(f"Missing required config section: {section}")
            
            # Validate workflows
            workflows = self.config.get('workflows', {})
            if not workflows:
                raise ValidationError("No workflows defined in configuration")
            
            # Validate components
            components = self.config.get('components', {})
            if not components:
                raise ValidationError("No components defined in configuration")
            
            self.logger.info("Orchestration configuration validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"Configuration validation failed: {e}")
            return False
    
    def process(self, input_data: Any) -> Any:
        """Process input data using the orchestration engine."""
        try:
            if isinstance(input_data, OrchestrationRequest):
                return self.execute_workflow(input_data)
            elif isinstance(input_data, str):
                # Assume it's a workflow name
                return self.execute_workflow_by_name(input_data, {})
            elif isinstance(input_data, dict):
                # Assume it's a workflow request
                workflow_name = input_data.get('workflow_name')
                if not workflow_name:
                    raise ProcessingError("Missing workflow_name in input data")
                return self.execute_workflow_by_name(workflow_name, input_data)
            else:
                raise ProcessingError(f"Unsupported input type: {type(input_data)}")
                
        except Exception as e:
            self.logger.error(f"Processing failed: {e}")
            raise ProcessingError(f"Processing failed: {e}")
    
    def execute_workflow(self, request: OrchestrationRequest) -> OrchestrationResponse:
        """Execute a workflow based on the request."""
        try:
            self.logger.info(f"Executing workflow: {request.workflow_name}")
            
            # Generate workflow ID
            workflow_id = f"{request.workflow_name}_{int(time.time())}_{self.workflow_counter}"
            self.workflow_counter += 1
            
            # Get workflow definition
            workflow_def = self.config.get('workflows', {}).get(request.workflow_name)
            if not workflow_def:
                raise ProcessingError(f"Workflow '{request.workflow_name}' not found")
            
            # Create workflow execution
            execution = WorkflowExecution(
                workflow_name=request.workflow_name,
                workflow_id=workflow_id,
                status=WorkflowStatus.RUNNING,
                start_time=time.time()
            )
            
            # Add steps to execution
            for step_def in workflow_def.get('steps', []):
                step = WorkflowStep(
                    name=step_def['name'],
                    component=step_def['component'],
                    method=step_def['method'],
                    required=step_def.get('required', True),
                    timeout_seconds=step_def.get('timeout_seconds', 300)
                )
                execution.steps.append(step)
            
            # Track active workflow
            self.active_workflows[workflow_id] = execution
            
            # Execute workflow steps
            try:
                self._execute_workflow_steps(execution, request)
                execution.status = WorkflowStatus.COMPLETED
                execution.end_time = time.time()
            except Exception as e:
                execution.status = WorkflowStatus.FAILED
                execution.end_time = time.time()
                execution.errors.append(str(e))
                self.logger.error(f"Workflow execution failed: {e}")
            
            # Move to completed workflows
            self.completed_workflows[workflow_id] = execution
            del self.active_workflows[workflow_id]
            
            # Create response
            response = OrchestrationResponse(
                success=execution.status == WorkflowStatus.COMPLETED,
                workflow_id=workflow_id,
                workflow_name=request.workflow_name,
                execution_time=execution.end_time - execution.start_time if execution.end_time else 0,
                results=execution.results,
                errors=execution.errors,
                warnings=[],
                metadata=execution.metadata
            )
            
            self.logger.info(f"Workflow execution completed: {workflow_id}")
            return response
            
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {e}")
            raise ProcessingError(f"Workflow execution failed: {e}")
    
    def execute_workflow_by_name(self, workflow_name: str, parameters: Dict[str, Any]) -> OrchestrationResponse:
        """Execute a workflow by name with parameters."""
        request = OrchestrationRequest(
            workflow_name=workflow_name,
            input_data=parameters,
            parameters=parameters
        )
        return self.execute_workflow(request)
    
    def _execute_workflow_steps(self, execution: WorkflowExecution, request: OrchestrationRequest):
        """Execute the steps of a workflow."""
        try:
            for step in execution.steps:
                step.status = StepStatus.RUNNING
                step.start_time = time.time()
                
                try:
                    # Get component
                    component = self.components.get(step.component)
                    if not component:
                        if step.required:
                            raise ProcessingError(f"Required component '{step.component}' not available")
                        else:
                            step.status = StepStatus.SKIPPED
                            continue
                    
                    # Execute step
                    result = self._execute_step(component, step, request)
                    
                    step.status = StepStatus.COMPLETED
                    step.end_time = time.time()
                    step.result = result
                    
                    # Store result
                    execution.results[step.name] = result
                    
                    self.logger.info(f"Step '{step.name}' completed successfully")
                    
                except Exception as e:
                    step.status = StepStatus.FAILED
                    step.end_time = time.time()
                    step.error = str(e)
                    
                    if step.required:
                        raise ProcessingError(f"Required step '{step.name}' failed: {e}")
                    else:
                        execution.errors.append(f"Optional step '{step.name}' failed: {e}")
                        self.logger.warning(f"Optional step '{step.name}' failed: {e}")
            
        except Exception as e:
            self.logger.error(f"Workflow steps execution failed: {e}")
            raise
    
    def _execute_step(self, component: BasePipeline, step: WorkflowStep, request: OrchestrationRequest) -> Any:
        """Execute a single workflow step."""
        try:
            method_name = step.method
            
            if not hasattr(component, method_name):
                raise ProcessingError(f"Method '{method_name}' not found in component '{step.component}'")
            
            method = getattr(component, method_name)
            
            # Prepare method arguments based on step name
            if step.name == "process_documents":
                # Process documents step
                input_dir = request.input_data.get('input_directory', str(self.input_dir))
                processing_request = ProcessingRequest(
                    input_directory=input_dir,
                    output_directory=str(self.processed_dir),
                    max_workers=request.parameters.get('max_workers', 4),
                    batch_size=request.parameters.get('batch_size', 8)
                )
                return method(processing_request)
            
            elif step.name == "build_rag_index":
                # Build RAG index step
                documents_directory = request.input_data.get('documents_directory', str(self.processed_dir))
                # Load documents first, then build index
                documents = component.load_documents(Path(documents_directory))
                return component.build_index(documents)
            
            elif step.name == "query_rag":
                # Query RAG step
                query = request.input_data.get('query', '')
                top_k = request.parameters.get('max_results', 5)
                return component.query(query, top_k=top_k)
            
            elif step.name == "generate_response":
                # Generate response step
                prompt = request.input_data.get('prompt', '')
                max_length = request.parameters.get('max_length', 512)
                temperature = request.parameters.get('temperature', 0.7)
                
                # Check if the method expects a GenerationRequest or a string
                if method_name == "generate_text_from_request":
                    generation_request = GenerationRequest(
                        prompt=prompt,
                        max_length=max_length,
                        temperature=temperature
                    )
                    return method(generation_request)
                else:
                    # For generate_text method, pass prompt as string and parameters as kwargs
                    return method(prompt, max_length=max_length, temperature=temperature)
            
            else:
                # Generic method call
                return method(request.input_data)
            
        except Exception as e:
            self.logger.error(f"Step execution failed: {e}")
            raise ProcessingError(f"Step execution failed: {e}")
    
    def get_workflow_status(self, workflow_id: str) -> Optional[WorkflowExecution]:
        """Get the status of a workflow execution."""
        return self.active_workflows.get(workflow_id) or self.completed_workflows.get(workflow_id)
    
    def list_workflows(self) -> List[str]:
        """List available workflows."""
        return list(self.config.get('workflows', {}).keys())
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get the overall system status."""
        try:
            status = {
                'orchestration_engine': {
                    'status': 'running',
                    'active_workflows': len(self.active_workflows),
                    'completed_workflows': len(self.completed_workflows),
                    'total_workflows': len(self.active_workflows) + len(self.completed_workflows)
                },
                'components': {}
            }
            
            # Check component status
            for name, component in self.components.items():
                try:
                    if hasattr(component, 'get_stats'):
                        stats = component.get_stats()
                        status['components'][name] = {
                            'status': 'available',
                            'stats': stats
                        }
                    else:
                        status['components'][name] = {
                            'status': 'available',
                            'stats': {}
                        }
                except Exception as e:
                    status['components'][name] = {
                        'status': 'error',
                        'error': str(e)
                    }
            
            return status
            
        except Exception as e:
            self.logger.error(f"Failed to get system status: {e}")
            return {'error': str(e)}
    
    def cleanup(self) -> bool:
        """Cleanup resources."""
        try:
            self.logger.info("Cleaning up Orchestration Engine")
            
            # Cancel active workflows
            for workflow_id in list(self.active_workflows.keys()):
                workflow = self.active_workflows[workflow_id]
                workflow.status = WorkflowStatus.CANCELLED
                workflow.end_time = time.time()
                self.completed_workflows[workflow_id] = workflow
                del self.active_workflows[workflow_id]
            
            # Cleanup components
            for name, component in self.components.items():
                try:
                    if hasattr(component, 'cleanup'):
                        component.cleanup()
                except Exception as e:
                    self.logger.warning(f"Failed to cleanup component {name}: {e}")
            
            self.logger.info("Orchestration Engine cleanup completed")
            return True
            
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")
            return False
