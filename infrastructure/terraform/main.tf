terraform {
  required_version = ">= 1.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    google = {
      source  = "hashicorp/google"
      version = "~> 4.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

provider "google" {
  project = var.gcp_project_id
  region  = var.gcp_region
}

# AWS Resources
resource "aws_s3_bucket" "ml_data" {
  bucket = "${var.project_name}-ml-data-${random_id.bucket_suffix.hex}"
}

resource "aws_s3_bucket_versioning" "ml_data_versioning" {
  bucket = aws_s3_bucket.ml_data.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "random_id" "bucket_suffix" {
  byte_length = 4
}

# GCP Resources
resource "google_storage_bucket" "ml_data_gcp" {
  name     = "${var.project_name}-ml-data-gcp-${random_id.bucket_suffix.hex}"
  location = var.gcp_region
  
  versioning {
    enabled = true
  }
}
