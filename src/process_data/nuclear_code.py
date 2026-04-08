"""
Nuclear Code Parser
Parses 10-digit fPdg nuclear codes in the format ±10LZZZAAAI
"""

class NuclearCode:
    def __init__(self, code):
        """
        Parse a nuclear code string or integer.
        
        Format: ±10LZZZAAAI
        - ± : sign (optional for antimatter)
        - 10: fixed prefix
        - L: number of strange quarks (1 digit)
        - ZZZ: total charge (3 digits, zero-padded)
        - AAA: total baryon number (3 digits, zero-padded)
        - I: isomer level (1 digit)
        """
        # Convert to string and handle sign
        code_str = str(code)
        
        if code_str.startswith('-'):
            self.is_antimatter = True
            code_str = code_str[1:]
        elif code_str.startswith('+'):
            self.is_antimatter = False
            code_str = code_str[1:]
        else:
            self.is_antimatter = False
        
        # Validate length
        if len(code_str) != 10:
            raise ValueError(f"Nuclear code must be 10 digits, got {len(code_str)}")
        
        # Validate prefix
        if code_str[:2] != '10':
            raise ValueError(f"Nuclear code must start with '10', got '{code_str[:2]}'")
        
        # Parse components
        self.L = int(code_str[2])      # Strange quarks
        self.Z = int(code_str[3:6])    # Charge
        self.A = int(code_str[6:9])    # Baryon number
        self.I = int(code_str[9])      # Isomer level
        
        # Calculate derived quantities
        self.n_p = self.Z              # Number of protons equals charge
        self.n_n = self.A - self.Z     # Number of neutrons
        self.n_Lambda = self.L         # Number of Lambda particles
        
        self.original_code = code
    
    def __str__(self):
        sign = '-' if self.is_antimatter else ''
        return f"{sign}10{self.L}{self.Z:03d}{self.A:03d}{self.I}"
    
    def __repr__(self):
        return f"NuclearCode('{self}')"
    
    def describe(self):
        """Return a human-readable description of the nucleus."""
        matter_type = "Anti-hypernucleus" if self.is_antimatter else "Hypernucleus"
        isomer_state = "ground state" if self.I == 0 else f"excited state (I={self.I})"
        
        description = [
            f"Nuclear Code: {self}",
            f"Type: {matter_type}",
            f"Protons (Z): {self.n_p}",
            f"Neutrons (n_n): {self.n_n}",
            f"Lambda particles (n_Λ): {self.n_Lambda}",
            f"Total baryon number (A): {self.A}",
            f"Total charge: {self.Z}",
            f"Strange quarks (L): {self.L}",
            f"Isomer level: {self.I} ({isomer_state})"
        ]
        
        return '\n'.join(description)


def parse_nuclear_code(code):
    """
    Parse a nuclear code and return a NuclearCode object.
    
    Args:
        code: String or integer representing the nuclear code
        
    Returns:
        NuclearCode object
    """
    return NuclearCode(code)

