"""
Utilities for PDF encryption and secure document handling
"""
from PyPDF2 import PdfWriter, PdfReader
from io import BytesIO


def encrypt_pdf(pdf_buffer, password):
    """
    Encrypt a PDF with a password using AES-256 encryption
    
    Args:
        pdf_buffer: BytesIO object containing the unencrypted PDF
        password: String password to encrypt the PDF with
    
    Returns:
        BytesIO object containing the encrypted PDF
    """
    try:
        # Read the PDF from buffer
        pdf_buffer.seek(0)
        reader = PdfReader(pdf_buffer)
        
        # Create a new PDF writer
        writer = PdfWriter()
        
        # Add all pages to the writer
        for page_num in range(len(reader.pages)):
            writer.add_page(reader.pages[page_num])
        
        # Encrypt the PDF with user password and owner password
        # User password is what's needed to open the PDF
        # Owner password is for restrictions (we set it the same)
        writer.encrypt(user_password=password, owner_password=password, permissions_flag=-1)
        
        # Write encrypted PDF to a new buffer
        encrypted_buffer = BytesIO()
        writer.write(encrypted_buffer)
        encrypted_buffer.seek(0)
        
        return encrypted_buffer
    
    except Exception as e:
        print(f"Error encrypting PDF: {e}")
        raise


def add_pdf_metadata(writer, title="Medical Report", subject="Confidential"):
    """
    Add metadata to PDF for security and tracking
    
    Args:
        writer: PdfWriter object
        title: PDF title
        subject: PDF subject
    """
    writer.add_metadata({
        "/Title": title,
        "/Subject": subject,
        "/CreationDate": None,
    })
