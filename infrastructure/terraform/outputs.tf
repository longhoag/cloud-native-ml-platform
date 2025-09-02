output "aws_s3_bucket_name" {
  description = "Name of the AWS S3 bucket"
  value       = aws_s3_bucket.ml_data.bucket
}

output "gcp_storage_bucket_name" {
  description = "Name of the GCP storage bucket"
  value       = google_storage_bucket.ml_data_gcp.name
}

output "aws_s3_bucket_arn" {
  description = "ARN of the AWS S3 bucket"
  value       = aws_s3_bucket.ml_data.arn
}
