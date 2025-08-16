@echo off
REM Enhanced RAG Pipeline Runner for Windows
REM This script activates the virtual environment and runs the master pipeline

echo ========================================
echo Enhanced RAG Pipeline Runner
echo ========================================

REM Check if virtual environment exists
if not exist "..\venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please ensure the virtual environment is set up in the parent directory.
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call "..\venv\Scripts\activate.bat"

REM Check if activation was successful
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment!
    pause
    exit /b 1
)

echo Virtual environment activated successfully!
echo.

REM Run the master pipeline
echo Starting Enhanced RAG Pipeline...
echo This will create enhanced RAG data for improved retrieval quality.
echo.

REM Check command line arguments
if "%1"=="--help" (
    echo Usage: run_pipeline.bat [options]
    echo.
    echo Options:
echo   --skip-preprocessing    Skip advanced preprocessing step
echo   --skip-indexing         Skip RAG index rebuild step
echo   --skip-testing          Skip query optimization testing step
echo   --cleanup               Clean up temporary files after successful execution
echo   --generate-docs         Generate documentation after successful execution
echo   --help                  Show this help message
    echo.
    echo Examples:
echo   run_pipeline.bat                    # Run complete RAG pipeline
echo   run_pipeline.bat --skip-preprocessing # Skip preprocessing
echo   run_pipeline.bat --cleanup          # Run with cleanup
echo   run_pipeline.bat --generate-docs    # Run with documentation
    pause
    exit /b 0
)

REM Run the pipeline with provided arguments
python master_pipeline.py %*

REM Check if pipeline was successful
if errorlevel 1 (
    echo.
    echo ERROR: Pipeline failed! Check the logs for details.
    echo Log file: master_pipeline.log
    pause
    exit /b 1
) else (
    echo.
    echo SUCCESS: Enhanced RAG Pipeline completed successfully!
echo Enhanced RAG system is ready for use!
echo Log file: master_pipeline.log
)

pause
