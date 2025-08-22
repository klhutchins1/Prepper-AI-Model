#!/usr/bin/env python3
"""CLI interface for the Prepper AI Model orchestration layer."""

import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Add orchestration to path
sys.path.append(str(Path(__file__).parent))

from orchestration_engine import OrchestrationEngine, OrchestrationRequest, OrchestrationResponse


class PrepperAICLI:
    """Command-line interface for the Prepper AI Model orchestration layer."""
    
    def __init__(self):
        """Initialize the CLI."""
        self.engine = None
        self.parser = self._create_parser()
    
    def _create_parser(self) -> argparse.ArgumentParser:
        """Create the command-line argument parser."""
        parser = argparse.ArgumentParser(
            description="Prepper AI Model - Document Processing and RAG Pipeline",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Process documents through the full pipeline
  python cli.py process --input data/input --output data/output

  # Query the RAG system
  python cli.py query --query "What is machine learning?"

  # Build RAG index from processed documents
  python cli.py build --input data/processed

  # Show system status
  python cli.py status

  # Clean temporary files
  python cli.py clean
            """
        )
        
        # Global options
        parser.add_argument(
            '--config', '-c',
            default='orchestration_config',
            help='Configuration name to use (default: orchestration_config)'
        )
        parser.add_argument(
            '--verbose', '-v',
            action='store_true',
            help='Enable verbose output'
        )
        parser.add_argument(
            '--json',
            action='store_true',
            help='Output results in JSON format'
        )
        
        # Subcommands
        subparsers = parser.add_subparsers(dest='command', help='Available commands')
        
        # Process command
        process_parser = subparsers.add_parser('process', help='Process documents through the full pipeline')
        process_parser.add_argument('--input', '-i', required=True, help='Input directory containing documents')
        process_parser.add_argument('--output', '-o', help='Output directory for processed results')
        process_parser.add_argument('--max-workers', type=int, default=4, help='Maximum number of workers')
        process_parser.add_argument('--batch-size', type=int, default=8, help='Batch size for processing')
        process_parser.add_argument('--workflow', choices=['full_pipeline', 'document_processing_only'], 
                                  default='full_pipeline', help='Workflow to execute')
        
        # Query command
        query_parser = subparsers.add_parser('query', help='Query the RAG system')
        query_parser.add_argument('--query', '-q', required=True, help='Query to execute')
        query_parser.add_argument('--max-results', type=int, default=5, help='Maximum number of results')
        query_parser.add_argument('--max-length', type=int, default=512, help='Maximum response length')
        query_parser.add_argument('--temperature', type=float, default=0.7, help='Response temperature')
        query_parser.add_argument('--workflow', choices=['query_only'], default='query_only', help='Workflow to execute')
        
        # Build command
        build_parser = subparsers.add_parser('build', help='Build RAG index from processed documents')
        build_parser.add_argument('--input', '-i', required=True, help='Input directory containing processed documents')
        build_parser.add_argument('--workflow', choices=['rag_only'], default='rag_only', help='Workflow to execute')
        
        # Status command
        status_parser = subparsers.add_parser('status', help='Show system status and health')
        
        # Clean command
        clean_parser = subparsers.add_parser('clean', help='Clean temporary files and caches')
        clean_parser.add_argument('--all', action='store_true', help='Clean all temporary files')
        
        # List command
        list_parser = subparsers.add_parser('list', help='List available workflows')
        
        return parser
    
    def initialize_engine(self, config_name: str) -> bool:
        """Initialize the orchestration engine."""
        try:
            print("🚀 Initializing Prepper AI Model...")
            self.engine = OrchestrationEngine(config_name)
            
            if self.engine.initialize():
                print("✅ Prepper AI Model initialized successfully")
                return True
            else:
                print("❌ Failed to initialize Prepper AI Model")
                return False
                
        except Exception as e:
            print(f"❌ Initialization error: {e}")
            return False
    
    def run(self, args: Optional[list] = None) -> int:
        """Run the CLI with the given arguments."""
        try:
            # Parse arguments
            parsed_args = self.parser.parse_args(args)
            
            # Initialize engine
            if not self.initialize_engine(parsed_args.config):
                return 1
            
            # Execute command
            if parsed_args.command == 'process':
                return self._handle_process(parsed_args)
            elif parsed_args.command == 'query':
                return self._handle_query(parsed_args)
            elif parsed_args.command == 'build':
                return self._handle_build(parsed_args)
            elif parsed_args.command == 'status':
                return self._handle_status(parsed_args)
            elif parsed_args.command == 'clean':
                return self._handle_clean(parsed_args)
            elif parsed_args.command == 'list':
                return self._handle_list(parsed_args)
            else:
                self.parser.print_help()
                return 1
                
        except KeyboardInterrupt:
            print("\n⚠️  Operation cancelled by user")
            return 1
        except Exception as e:
            print(f"❌ Error: {e}")
            if self.engine:
                self.engine.cleanup()
            return 1
        finally:
            if self.engine:
                self.engine.cleanup()
    
    def _handle_process(self, args) -> int:
        """Handle the process command."""
        try:
            print(f"📄 Processing documents from: {args.input}")
            
            # Prepare request
            request = OrchestrationRequest(
                workflow_name=args.workflow,
                input_data={
                    'input_directory': args.input,
                    'output_directory': args.output or 'data/output'
                },
                parameters={
                    'max_workers': args.max_workers,
                    'batch_size': args.batch_size
                }
            )
            
            # Execute workflow
            response = self.engine.execute_workflow(request)
            
            # Display results
            self._display_response(response, args)
            
            return 0 if response.success else 1
            
        except Exception as e:
            print(f"❌ Processing failed: {e}")
            return 1
    
    def _handle_query(self, args) -> int:
        """Handle the query command."""
        try:
            print(f"🔍 Querying: {args.query}")
            
            # Prepare request
            request = OrchestrationRequest(
                workflow_name=args.workflow,
                input_data={
                    'query': args.query,
                    'prompt': f"Based on the retrieved information, answer: {args.query}"
                },
                parameters={
                    'max_results': args.max_results,
                    'max_length': args.max_length,
                    'temperature': args.temperature
                }
            )
            
            # Execute workflow
            response = self.engine.execute_workflow(request)
            
            # Display results
            self._display_response(response, args)
            
            return 0 if response.success else 1
            
        except Exception as e:
            print(f"❌ Query failed: {e}")
            return 1
    
    def _handle_build(self, args) -> int:
        """Handle the build command."""
        try:
            print(f"🏗️  Building RAG index from: {args.input}")
            
            # Prepare request
            request = OrchestrationRequest(
                workflow_name=args.workflow,
                input_data={
                    'documents_directory': args.input
                }
            )
            
            # Execute workflow
            response = self.engine.execute_workflow(request)
            
            # Display results
            self._display_response(response, args)
            
            return 0 if response.success else 1
            
        except Exception as e:
            print(f"❌ Build failed: {e}")
            return 1
    
    def _handle_status(self, args) -> int:
        """Handle the status command."""
        try:
            print("📊 System Status")
            print("=" * 50)
            
            status = self.engine.get_system_status()
            
            if args.json:
                print(json.dumps(status, indent=2))
            else:
                self._display_status(status)
            
            return 0
            
        except Exception as e:
            print(f"❌ Status check failed: {e}")
            return 1
    
    def _handle_clean(self, args) -> int:
        """Handle the clean command."""
        try:
            print("🧹 Cleaning temporary files...")
            
            # Clean orchestration engine
            if self.engine:
                self.engine.cleanup()
            
            # Clean component caches
            for name, component in self.engine.components.items():
                try:
                    if hasattr(component, 'cleanup'):
                        component.cleanup()
                        print(f"✅ Cleaned {name} component")
                except Exception as e:
                    print(f"⚠️  Warning: Failed to clean {name} component: {e}")
            
            print("✅ Cleanup completed")
            return 0
            
        except Exception as e:
            print(f"❌ Cleanup failed: {e}")
            return 1
    
    def _handle_list(self, args) -> int:
        """Handle the list command."""
        try:
            print("📋 Available Workflows")
            print("=" * 30)
            
            workflows = self.engine.list_workflows()
            
            if args.json:
                print(json.dumps(workflows, indent=2))
            else:
                for workflow in workflows:
                    workflow_def = self.engine.config.get('workflows', {}).get(workflow, {})
                    description = workflow_def.get('description', 'No description available')
                    print(f"• {workflow}: {description}")
            
            return 0
            
        except Exception as e:
            print(f"❌ Failed to list workflows: {e}")
            return 1
    
    def _display_response(self, response: OrchestrationResponse, args) -> None:
        """Display workflow response."""
        if args.json:
            # JSON output
            output = {
                'success': response.success,
                'workflow_id': response.workflow_id,
                'workflow_name': response.workflow_name,
                'execution_time': response.execution_time,
                'results': response.results,
                'errors': response.errors,
                'warnings': response.warnings,
                'metadata': response.metadata
            }
            print(json.dumps(output, indent=2))
        else:
            # Human-readable output
            print(f"\n📋 Workflow Results")
            print(f"   ID: {response.workflow_id}")
            print(f"   Name: {response.workflow_name}")
            print(f"   Status: {'✅ Success' if response.success else '❌ Failed'}")
            print(f"   Execution Time: {response.execution_time:.2f} seconds")
            
            if response.results:
                print(f"\n📊 Results:")
                for step_name, result in response.results.items():
                    print(f"   • {step_name}: {type(result).__name__}")
                    
                    # Display specific result content based on step type
                    if step_name == 'query_rag' and isinstance(result, dict):
                        # Display RAG query results
                        query = result.get('query', '')
                        results = result.get('results', [])
                        total_results = result.get('total_results', 0)
                        
                        print(f"     Query: '{query}'")
                        print(f"     Found: {total_results} results")
                        
                        if results:
                            print(f"     📄 Top Results:")
                            for i, res in enumerate(results[:3], 1):  # Show top 3 results
                                content = res.get('content', '')[:200] + '...' if len(res.get('content', '')) > 200 else res.get('content', '')
                                score = res.get('score', 0)
                                print(f"       {i}. Score: {score:.3f}")
                                print(f"          {content}")
                                print()
                    
                    elif step_name == 'generate_response' and hasattr(result, 'generated_text'):
                        # Display generated response
                        print(f"     🤖 Generated Response:")
                        print(f"       {result.generated_text}")
                        if hasattr(result, 'tokens_generated'):
                            print(f"       Tokens: {result.tokens_generated}")
                        if hasattr(result, 'generation_time'):
                            print(f"       Time: {result.generation_time:.2f}s")
                    
                    # Generic attributes for other results
                    if hasattr(result, 'success'):
                        print(f"     Success: {result.success}")
                    if hasattr(result, 'processing_time'):
                        print(f"     Time: {result.processing_time:.2f}s")
            
            if response.errors:
                print(f"\n❌ Errors:")
                for error in response.errors:
                    print(f"   • {error}")
            
            if response.warnings:
                print(f"\n⚠️  Warnings:")
                for warning in response.warnings:
                    print(f"   • {warning}")
    
    def _display_status(self, status: Dict[str, Any]) -> None:
        """Display system status in human-readable format."""
        # Orchestration engine status
        engine_status = status.get('orchestration_engine', {})
        print(f"🔄 Orchestration Engine: {engine_status.get('status', 'unknown')}")
        print(f"   Active Workflows: {engine_status.get('active_workflows', 0)}")
        print(f"   Completed Workflows: {engine_status.get('completed_workflows', 0)}")
        print(f"   Total Workflows: {engine_status.get('total_workflows', 0)}")
        
        # Component status
        print(f"\n🔧 Components:")
        components = status.get('components', {})
        for name, component_status in components.items():
            status_text = component_status.get('status', 'unknown')
            status_icon = '✅' if status_text == 'available' else '❌' if status_text == 'error' else '⚠️'
            print(f"   {status_icon} {name}: {status_text}")
            
            if 'error' in component_status:
                print(f"     Error: {component_status['error']}")


def main():
    """Main entry point for the CLI."""
    cli = PrepperAICLI()
    return cli.run()


if __name__ == "__main__":
    sys.exit(main())
