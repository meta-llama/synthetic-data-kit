# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.
# Context Manager
from pathlib import Path
from typing import Optional, Dict, Any
import os

from synthetic_data_kit.utils.config import DEFAULT_CONFIG_PATH, load_config, get_path_config


def data_directories(config: Dict[str, Any]) -> Dict[str, str]:
    """Return the input and output directories used by the pipeline."""
    output = config.get("paths", {}).get("output", {})
    return {
        "input": get_path_config(config, "input"),
        **{
            name: output.get(name, f"data/{name}")
            for name in ("parsed", "generated", "curated", "final")
        },
    }


class AppContext:
    """Context manager for global app state"""
    
    def __init__(
        self, config_path: Optional[Path] = None, *, create_data_dirs: bool = True
    ):
        """Initialize app context"""
        self.config_path = config_path or DEFAULT_CONFIG_PATH
        self.config: Dict[str, Any] = {}
        
        if create_data_dirs:
            self._ensure_data_dirs()
        
    # Why have separeate folders? Yes ideally you should just be able to ingest an input folder and have everything being ingested and converted BUT
    # Managing context window is hard and there are more edge cases which needs to be handled carefully
    # it's also easier to debug in alpha if we have multiple files. 
    def _ensure_data_dirs(self, config: Optional[Dict[str, Any]] = None) -> None:
        """Create pipeline directories for commands that process data."""
        if config is None:
            config = load_config(self.config_path)
        for path in data_directories(config).values():
            os.makedirs(path, exist_ok=True)
