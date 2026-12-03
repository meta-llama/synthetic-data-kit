"""Functional tests for preview mode across all CLI commands."""

import os
import shutil
import tempfile
import json
from unittest.mock import patch

import pytest


@pytest.mark.functional
def test_ingest_preview_mode(patch_config):
    """Test ingest command with --preview flag."""
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create test files
        txt_file = os.path.join(temp_dir, "test.txt")
        with open(txt_file, "w") as f:
            f.write("Test content")
            
        pdf_file = os.path.join(temp_dir, "test.pdf")
        with open(pdf_file, "w") as f:
            f.write("PDF content")
            
        # Mock CLI execution
        with patch('sys.argv', ['synthetic-data-kit', 'ingest', temp_dir, '--preview']):
            from synthetic_data_kit.cli import app
            from typer.testing import CliRunner
            
            runner = CliRunner()
            result = runner.invoke(app, ['ingest', temp_dir, '--preview'])
            
            # Should show preview without processing
            assert result.exit_code == 0
            assert "Preview:" in result.stdout
            assert "Total files:" in result.stdout
            assert "Supported files:" in result.stdout
            assert "test.txt" in result.stdout
            assert "test.pdf" in result.stdout
            assert "To process these files, run:" in result.stdout
            
    finally:
        # Clean up
        for filename in os.listdir(temp_dir):
            os.unlink(os.path.join(temp_dir, filename))
        os.rmdir(temp_dir)


@pytest.mark.functional
def test_create_preview_mode(patch_config):
    """Test create command with --preview flag."""
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create test .txt files for create command
        txt_file1 = os.path.join(temp_dir, "test1.txt")
        with open(txt_file1, "w") as f:
            f.write("Test content 1")
            
        txt_file2 = os.path.join(temp_dir, "test2.txt")
        with open(txt_file2, "w") as f:
            f.write("Test content 2")
            
        # Mock CLI execution
        from synthetic_data_kit.cli import app
        from typer.testing import CliRunner
        
        runner = CliRunner()
        result = runner.invoke(app, ['create', temp_dir, '--type', 'qa', '--preview'])
        
        # Should show preview without processing
        assert result.exit_code == 0
        assert "Preview:" in result.stdout
        assert "qa processing" in result.stdout
        assert "Total files:" in result.stdout
        assert "Supported files: 2" in result.stdout
        assert "test1.txt" in result.stdout
        assert "test2.txt" in result.stdout
        
    finally:
        # Clean up
        for filename in os.listdir(temp_dir):
            os.unlink(os.path.join(temp_dir, filename))
        os.rmdir(temp_dir)


@pytest.mark.functional
def test_curate_preview_mode(patch_config):
    """Test curate command with --preview flag."""
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create test .json files for curate command
        json_file1 = os.path.join(temp_dir, "test1.json")
        with open(json_file1, "w") as f:
            json.dump({"qa_pairs": [{"question": "Q1?", "answer": "A1."}]}, f)
            
        json_file2 = os.path.join(temp_dir, "test2.json") 
        with open(json_file2, "w") as f:
            json.dump({"qa_pairs": [{"question": "Q2?", "answer": "A2."}]}, f)
            
        # Mock CLI execution
        from synthetic_data_kit.cli import app
        from typer.testing import CliRunner
        
        runner = CliRunner()
        result = runner.invoke(app, ['curate', temp_dir, '--threshold', '7.0', '--preview'])
        
        # Should show preview without processing
        assert result.exit_code == 0
        assert "Preview:" in result.stdout
        assert "curation" in result.stdout
        assert "Total files:" in result.stdout
        assert "Supported files: 2" in result.stdout
        assert "test1.json" in result.stdout
        assert "test2.json" in result.stdout
        
    finally:
        # Clean up
        for filename in os.listdir(temp_dir):
            os.unlink(os.path.join(temp_dir, filename))
        os.rmdir(temp_dir)


@pytest.mark.functional
def test_save_as_preview_mode(patch_config):
    """Test save-as command with --preview flag."""
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create test .json files for save-as command
        json_file1 = os.path.join(temp_dir, "test1.json")
        with open(json_file1, "w") as f:
            json.dump({"qa_pairs": [{"question": "Q1?", "answer": "A1."}]}, f)
            
        json_file2 = os.path.join(temp_dir, "test2.json")
        with open(json_file2, "w") as f:
            json.dump({"qa_pairs": [{"question": "Q2?", "answer": "A2."}]}, f)
            
        # Mock CLI execution
        from synthetic_data_kit.cli import app
        from typer.testing import CliRunner
        
        runner = CliRunner()
        result = runner.invoke(app, ['save-as', temp_dir, '--format', 'alpaca', '--preview'])
        
        # Should show preview without processing
        assert result.exit_code == 0
        assert "Preview:" in result.stdout
        assert "for format" in result.stdout and "conversion" in result.stdout  # Handle line breaks
        assert "Total files:" in result.stdout
        assert "Supported files: 2" in result.stdout
        assert "alpaca format" in result.stdout
        assert "test1.json" in result.stdout
        assert "test2.json" in result.stdout
        
    finally:
        # Clean up
        for filename in os.listdir(temp_dir):
            os.unlink(os.path.join(temp_dir, filename))
        os.rmdir(temp_dir)


@pytest.mark.functional
def test_preview_mode_empty_directory(patch_config):
    """Test preview mode with empty directory."""
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Test with empty directory
        from synthetic_data_kit.cli import app
        from typer.testing import CliRunner
        
        runner = CliRunner()
        result = runner.invoke(app, ['ingest', temp_dir, '--preview'])
        
        # Should handle empty directory gracefully
        assert result.exit_code == 0
        assert "Preview:" in result.stdout
        assert "Total files: 0" in result.stdout
        assert "No supported files found" in result.stdout
        
    finally:
        os.rmdir(temp_dir)


@pytest.mark.functional
def test_ingest_preview_single_file_does_not_process(patch_config):
    """Preview mode on a single file shows what would happen and writes nothing."""
    from synthetic_data_kit.cli import app
    from typer.testing import CliRunner

    temp_dir = tempfile.mkdtemp()
    try:
        input_file = os.path.join(temp_dir, "doc.txt")
        with open(input_file, "w") as f:
            f.write("Test content")
        output_dir = os.path.join(temp_dir, "out")

        with patch("synthetic_data_kit.core.ingest.process_file") as mock_process:
            runner = CliRunner()
            result = runner.invoke(
                app, ["ingest", input_file, "--preview", "--output-dir", output_dir]
            )

        assert result.exit_code == 0
        mock_process.assert_not_called()
        assert not os.path.exists(output_dir)
        assert "Preview:" in result.stdout
        assert "doc.txt" in result.stdout
        assert "To process this file, run:" in result.stdout
        assert "Processing single file" not in result.stdout
    finally:
        shutil.rmtree(temp_dir)


@pytest.mark.functional
def test_ingest_preview_single_file_writes_no_dataset(patch_config):
    """Without mocks, preview mode on a single file must not create a .lance dataset."""
    from synthetic_data_kit.cli import app
    from typer.testing import CliRunner

    temp_dir = tempfile.mkdtemp()
    try:
        input_file = os.path.join(temp_dir, "doc.txt")
        with open(input_file, "w") as f:
            f.write("Test content")
        output_dir = os.path.join(temp_dir, "out")

        runner = CliRunner()
        result = runner.invoke(
            app, ["ingest", input_file, "--preview", "--output-dir", output_dir]
        )

        assert result.exit_code == 0
        assert not os.path.exists(os.path.join(output_dir, "doc.lance"))
        assert not os.path.exists(output_dir)
    finally:
        shutil.rmtree(temp_dir)


@pytest.mark.functional
def test_ingest_preview_single_file_missing(patch_config):
    """Preview mode reports a missing file instead of processing it."""
    from synthetic_data_kit.cli import app
    from typer.testing import CliRunner

    temp_dir = tempfile.mkdtemp()
    try:
        missing = os.path.join(temp_dir, "missing.txt")
        with patch("synthetic_data_kit.core.ingest.process_file") as mock_process:
            runner = CliRunner()
            result = runner.invoke(app, ["ingest", missing, "--preview"])

        mock_process.assert_not_called()
        assert "File not found" in result.stdout
    finally:
        shutil.rmtree(temp_dir)


@pytest.mark.functional
def test_ingest_preview_single_file_unsupported_extension(patch_config):
    """Preview mode reports an unsupported extension instead of processing it."""
    from synthetic_data_kit.cli import app
    from typer.testing import CliRunner

    temp_dir = tempfile.mkdtemp()
    try:
        input_file = os.path.join(temp_dir, "data.xyz")
        with open(input_file, "w") as f:
            f.write("Test content")
        with patch("synthetic_data_kit.core.ingest.process_file") as mock_process:
            runner = CliRunner()
            result = runner.invoke(app, ["ingest", input_file, "--preview"])

        mock_process.assert_not_called()
        assert "Unsupported file extension" in result.stdout
    finally:
        shutil.rmtree(temp_dir)
