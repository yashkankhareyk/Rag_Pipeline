# security/__init__.py
"""
Security module for PDF RAG pipeline
Provides input/output scanning, PII detection, and validation
"""

from .guards import (
    # Main scanning functions
    scan_input,
    scan_output,
    
    # PII functions
    detect_pii_presidio,
    redact_pii_presidio,
    
    # Validation
    validate_with_guardrails,
    
    # Status functions
    get_security_status,
    print_security_status,
    
    # Scanners (for custom configuration if needed)
    input_scanners,
    output_scanners,
    
    # Engines (for advanced usage)
    simple_output_validation,
    # guard,
    analyzer,
    anonymizer,
    
    # Configuration
    PII_ENTITIES,
    DEBUG
)

__version__ = "1.0.0"

__all__ = [
    # Main functions
    "scan_input",
    "scan_output",
    "detect_pii_presidio",
    "redact_pii_presidio",
    "validate_with_guardrails",
    
    # Status
    "get_security_status",
    "print_security_status",
    
    # Scanners
    "input_scanners",
    "output_scanners",
    
    # Engines
    "guard",
    "analyzer",
    "anonymizer",
    
    # Config
    "PII_ENTITIES",
    "DEBUG"
]

# Auto-print security status on import (optional - comment out if not needed)
# print_security_status()